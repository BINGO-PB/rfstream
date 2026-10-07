/*
 * rfstreamd - RTL-SDR to UDP CU8 acquisition daemon.
 *
 * Responsibilities:
 *   - acquire native RTL-SDR CU8 blocks;
 *   - add the fixed 40-byte RFStream v1 header;
 *   - send datagrams at the pace dictated by the sample rate;
 *   - serve a newline-delimited JSON control plane (status/start/stop/set).
 *
 * The daemon performs no DSP: frequency shifting, filtering and FFT belong to
 * the client, which keeps the appliance small enough for a Raspberry Pi.
 *
 * Wire contract: see docs/PROTOCOL.md.
 */

#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <pthread.h>
#include <rtl-sdr.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define RFST_VERSION 1
#define RFST_FORMAT_CU8 1
#define PAYLOAD_BYTES 1400
#define SAMPLES_PER_PACKET (PAYLOAD_BYTES / 2)
#define PACKET_BYTES (40 + PAYLOAD_BYTES)
#define CONTROL_LINE_BYTES 512
#define CONTROL_ACCEPT_TIMEOUT_US 200000
#define SHUTDOWN_POLL_NS 100000000L
#define DEFAULT_DATA_PORT 50000
#define DEFAULT_CONTROL_PORT 50001
#define GAIN_TEXT_BYTES 32

static volatile sig_atomic_t running = 1;

/* Set when a signal asks us to stop.  Without it, main() cannot tell a clean
 * shutdown from a read loop that died on a USB error -- and a failure that
 * exits 0 makes `Restart=on-failure` a no-op, which is how the daemon used to
 * disappear after an over-current reset and leave the control port closed. */
static volatile sig_atomic_t shutdown_requested = 0;

/* Shared state: the acquisition callback and the control thread both touch it,
 * so every access goes through state_lock. */
static pthread_mutex_t state_lock = PTHREAD_MUTEX_INITIALIZER;
static int streaming = 0;
static uint64_t sequence_no = 0;
static uint64_t sample_index = 0;
static uint64_t center_frequency = 1420000000ULL;
static uint32_t sample_rate = 2400000U;
static int gain_auto = 1;
static double gain_db = 0.0;
static char gain_text[GAIN_TEXT_BYTES] = "\"auto\"";

static int sockfd = -1;
static struct sockaddr_in destination;
static rtlsdr_dev_t *device = NULL;
static char control_host[64] = "0.0.0.0";
static int control_port = DEFAULT_CONTROL_PORT;
static int control_enabled = 1;
static char data_host[64] = "";
static int data_port = DEFAULT_DATA_PORT;

static uint64_t htonll(uint64_t x) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return ((uint64_t)htonl((uint32_t)(x >> 32))) |
           ((uint64_t)htonl((uint32_t)x) << 32);
#else
    return x;
#endif
}

static void put16(uint8_t **p, uint16_t v) {
    v = htons(v);
    memcpy(*p, &v, 2);
    *p += 2;
}

static void put32(uint8_t **p, uint32_t v) {
    v = htonl(v);
    memcpy(*p, &v, 4);
    *p += 4;
}

static void put64(uint8_t **p, uint64_t v) {
    v = htonll(v);
    memcpy(*p, &v, 8);
    *p += 8;
}

static size_t make_header(uint8_t *out, uint64_t seq, uint64_t idx, uint64_t fc,
                          uint32_t fs, uint16_t nsamples) {
    uint8_t *p = out;
    memcpy(p, "RFST", 4);
    p += 4;
    put16(&p, RFST_VERSION);
    put16(&p, 0);
    put64(&p, seq);
    put64(&p, idx);
    put64(&p, fc);
    put32(&p, fs);
    put16(&p, nsamples);
    *p++ = RFST_FORMAT_CU8;
    *p++ = 0;
    return (size_t)(p - out);
}

static void on_signal(int sig) {
    (void)sig;
    shutdown_requested = 1;
    running = 0;
}

/* ------------------------------------------------------------------------- */
/* Minimal JSON reader/writer                                                */
/*                                                                           */
/* The control protocol is deliberately tiny, so a full parser would be more  */
/* risk than value on an appliance.  These helpers accept exactly the subset  */
/* documented in docs/PROTOCOL.md.                                            */
/* ------------------------------------------------------------------------- */

static const char *json_value(const char *json, const char *key) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *pos = strstr(json, pattern);
    if (pos == NULL) {
        return NULL;
    }
    pos += strlen(pattern);
    while (*pos == ' ' || *pos == '\t') {
        pos++;
    }
    if (*pos != ':') {
        return NULL;
    }
    pos++;
    while (*pos == ' ' || *pos == '\t') {
        pos++;
    }
    return pos;
}

static int json_get_string(const char *json, const char *key, char *out, size_t out_size) {
    const char *pos = json_value(json, key);
    if (pos == NULL || *pos != '"') {
        return 0;
    }
    pos++;
    size_t written = 0;
    while (*pos != '\0' && *pos != '"' && written + 1 < out_size) {
        out[written++] = *pos++;
    }
    out[written] = '\0';
    return *pos == '"';
}

static int json_get_uint64(const char *json, const char *key, uint64_t *out) {
    const char *pos = json_value(json, key);
    if (pos == NULL) {
        return 0;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long value = strtoull(pos, &end, 10);
    if (end == pos || errno != 0) {
        return 0;
    }
    *out = (uint64_t)value;
    return 1;
}

static int json_get_double(const char *json, const char *key, double *out) {
    const char *pos = json_value(json, key);
    if (pos == NULL || *pos == '"') {
        return 0;
    }
    char *end = NULL;
    errno = 0;
    double value = strtod(pos, &end);
    if (end == pos || errno != 0) {
        return 0;
    }
    *out = value;
    return 1;
}

static void build_status(char *out, size_t out_size) {
    pthread_mutex_lock(&state_lock);
    snprintf(out, out_size,
             "{\"ok\":true,\"streaming\":%s,\"sample_rate\":%" PRIu32
             ",\"center_frequency\":%" PRIu64
             ",\"gain\":%s,\"data_host\":\"%s\",\"data_port\":%d,"
             "\"format\":\"CU8\",\"protocol\":%d,\"samples_sent\":%" PRIu64
             ",\"packets_sent\":%" PRIu64 ",\"control\":%s}",
             streaming ? "true" : "false", sample_rate, center_frequency, gain_text,
             data_host, data_port, RFST_VERSION, sample_index, sequence_no,
             control_enabled ? "true" : "false");
    pthread_mutex_unlock(&state_lock);
}

static void apply_gain(void) {
    if (device == NULL) {
        return;
    }
    if (gain_auto) {
        rtlsdr_set_tuner_gain_mode(device, 0);
    } else {
        rtlsdr_set_tuner_gain_mode(device, 1);
        rtlsdr_set_tuner_gain(device, (int)(gain_db * 10.0));
    }
}

static int apply_settings(const char *line) {
    uint64_t new_fc = 0;
    uint64_t new_fs = 0;
    double new_gain_db = 0.0;
    char gain_value[GAIN_TEXT_BYTES];
    int has_fc = json_get_uint64(line, "center_frequency", &new_fc);
    int has_fs = json_get_uint64(line, "sample_rate", &new_fs);
    int has_gain_text = json_get_string(line, "gain", gain_value, sizeof(gain_value));
    int has_gain_number = json_get_double(line, "gain", &new_gain_db);
    int gain_auto_requested = has_gain_text && strcmp(gain_value, "auto") == 0;

    if (!has_fc && !has_fs && !has_gain_text && !has_gain_number) {
        return 0;
    }

    pthread_mutex_lock(&state_lock);
    if (has_fc) {
        center_frequency = new_fc;
    }
    if (has_fs) {
        sample_rate = (uint32_t)new_fs;
    }
    if (gain_auto_requested) {
        gain_auto = 1;
        snprintf(gain_text, sizeof(gain_text), "\"auto\"");
    } else if (has_gain_number) {
        gain_auto = 0;
        gain_db = new_gain_db;
        snprintf(gain_text, sizeof(gain_text), "%.1f", new_gain_db);
    }
    pthread_mutex_unlock(&state_lock);

    /* Device access happens outside the lock: USB control transfers are slow and
     * must never block the acquisition callback's critical section.  Applying
     * tuner changes while streaming matches the behaviour of rtl_tcp.
     *
     * rtlsdr_reset_buffer() is deliberately NOT called here.  It clears the bulk
     * endpoint while the async loop has transfers in flight, which permanently
     * stalls the read loop: the daemon keeps answering `ok` and `streaming`
     * while delivering nothing.  The reset is unnecessary anyway because the
     * callback drops every sample while streaming is off, and each datagram
     * carries the fc/fs it was captured with. */
    if (device != NULL) {
        if (has_fc) {
            int rc = rtlsdr_set_center_freq(device, (uint32_t)new_fc);
            if (rc < 0) {
                fprintf(stderr, "warning: set center frequency failed: %d\n", rc);
            }
        }
        if (has_fs) {
            int rc = rtlsdr_set_sample_rate(device, (uint32_t)new_fs);
            if (rc < 0) {
                fprintf(stderr, "warning: set sample rate failed: %d\n", rc);
            }
        }
        if (gain_auto_requested || has_gain_number) {
            apply_gain();
        }
    }
    return 1;
}

static void handle_request(const char *line, char *response, size_t response_size) {
    char cmd[32];
    if (!json_get_string(line, "cmd", cmd, sizeof(cmd))) {
        snprintf(response, response_size, "{\"ok\":false,\"error\":\"missing cmd\"}");
        return;
    }
    if (strcmp(cmd, "status") == 0) {
        build_status(response, response_size);
        return;
    }
    if (strcmp(cmd, "start") == 0) {
        /* Restart counters so a stopped then started stream stays continuous. */
        pthread_mutex_lock(&state_lock);
        streaming = 1;
        sequence_no = 0;
        sample_index = 0;
        pthread_mutex_unlock(&state_lock);
        build_status(response, response_size);
        return;
    }
    if (strcmp(cmd, "stop") == 0) {
        pthread_mutex_lock(&state_lock);
        streaming = 0;
        pthread_mutex_unlock(&state_lock);
        build_status(response, response_size);
        return;
    }
    if (strcmp(cmd, "set") == 0) {
        if (!apply_settings(line)) {
            snprintf(response, response_size,
                     "{\"ok\":false,\"error\":\"set needs center_frequency, sample_rate "
                     "or gain\"}");
            return;
        }
        build_status(response, response_size);
        return;
    }
    snprintf(response, response_size, "{\"ok\":false,\"error\":\"unknown command\"}");
}

static void *control_worker(void *arg) {
    (void)arg;
    int server = socket(AF_INET, SOCK_STREAM, 0);
    if (server < 0) {
        perror("control socket");
        return NULL;
    }
    int reuse = 1;
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    struct sockaddr_in address;
    memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_port = htons((uint16_t)control_port);
    if (strcmp(control_host, "0.0.0.0") == 0) {
        address.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, control_host, &address.sin_addr) != 1) {
        fprintf(stderr, "rfstreamd: invalid control host %s\n", control_host);
        close(server);
        return NULL;
    }
    if (bind(server, (struct sockaddr *)&address, sizeof(address)) < 0) {
        perror("control bind");
        close(server);
        return NULL;
    }
    if (listen(server, 4) < 0) {
        perror("control listen");
        close(server);
        return NULL;
    }

    fprintf(stderr, "rfstreamd: control listening on %s:%d\n", control_host, control_port);

    struct timeval timeout;
    timeout.tv_sec = 0;
    timeout.tv_usec = CONTROL_ACCEPT_TIMEOUT_US;

    while (running) {
        setsockopt(server, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        int client = accept(server, NULL, NULL);
        if (client < 0) {
            continue; /* timeout or interrupted accept */
        }
        char line[CONTROL_LINE_BYTES];
        ssize_t received = recv(client, line, sizeof(line) - 1, 0);
        if (received > 0) {
            line[received] = '\0';
            char response[CONTROL_LINE_BYTES];
            handle_request(line, response, sizeof(response));
            if (send(client, response, strlen(response), 0) < 0) {
                perror("control send");
            }
        }
        close(client);
    }
    close(server);
    return NULL;
}

static void rtl_callback(unsigned char *buf, uint32_t len, void *ctx) {
    (void)ctx;
    uint8_t packet[PACKET_BYTES];

    pthread_mutex_lock(&state_lock);
    int active = streaming;
    uint64_t seq = sequence_no;
    uint64_t idx = sample_index;
    uint64_t fc = center_frequency;
    uint32_t fs = sample_rate;
    pthread_mutex_unlock(&state_lock);

    /* Samples captured while stopped are dropped.  `start` restarts both
     * counters, which is what keeps a stopped/started stream contiguous from the
     * client's point of view (see docs/PROTOCOL.md). */
    if (!active) {
        return;
    }

    uint32_t offset = 0;
    while (running && offset + 1 < len) {
        uint32_t available_samples = (len - offset) / 2;
        uint16_t nsamples = available_samples > SAMPLES_PER_PACKET ? SAMPLES_PER_PACKET
                                                                  : (uint16_t)available_samples;
        size_t header_len = make_header(packet, seq, idx, fc, fs, nsamples);
        memcpy(packet + header_len, buf + offset, (size_t)nsamples * 2);

        ssize_t sent = sendto(sockfd, packet, header_len + (size_t)nsamples * 2, 0,
                              (struct sockaddr *)&destination, sizeof(destination));
        if (sent < 0 && errno != EINTR) {
            perror("sendto");
        }

        offset += (uint32_t)nsamples * 2;
        idx += nsamples;
        seq++;
    }

    pthread_mutex_lock(&state_lock);
    sequence_no = seq;
    sample_index = idx;
    pthread_mutex_unlock(&state_lock);
}

/* The read loop blocks until the transfers are cancelled.  Running it on its own
 * thread keeps main free to react to signals, and lets a failed read loop stop
 * the daemon instead of letting it report success forever. */
static void *reader_worker(void *arg) {
    (void)arg;
    int rc = rtlsdr_read_async(device, rtl_callback, NULL, 0, 0);
    if (rc < 0) {
        fprintf(stderr, "rfstreamd: rtlsdr_read_async failed: %d\n", rc);
    }
    if (!shutdown_requested) {
        /* The read loop died on its own, so the device went away underneath us
         * (a brownout on the Raspberry Pi trips the hub's over-current switch).
         * Every pending transfer reports the failure at once, each callback
         * calls rtlsdr_cancel_async, and closing the device while that teardown
         * is still running aborts inside libusb on `usbi_mutex_lock`.  Leave at
         * once rather than join a teardown that cannot be made safe: the exit
         * code is what tells systemd to bring us back, and the kernel reclaims
         * the descriptors.  stderr is unbuffered, so the message above is out. */
        _exit(3);
    }
    running = 0;
    return NULL;
}

static void usage(FILE *stream, const char *prog) {
    fprintf(stream,
            "Usage: %s --host IP [--port 50000] [--freq 1420000000]\n"
            "          [--rate 2400000] [--gain auto|DB] [--device 0]\n"
            "          [--control-host 0.0.0.0] [--control-port 50001]\n"
            "          [--no-control] [--autostart] [--help]\n",
            prog);
}

int main(int argc, char **argv) {
    const char *host = NULL;
    int device_index = 0;
    const char *gain_arg = "auto";
    int autostart = 0;

    static struct option opts[] = {
        {"host", required_argument, 0, 'h'},
        {"port", required_argument, 0, 'p'},
        {"freq", required_argument, 0, 'f'},
        {"rate", required_argument, 0, 'r'},
        {"gain", required_argument, 0, 'g'},
        {"device", required_argument, 0, 'd'},
        {"control-host", required_argument, 0, 'C'},
        {"control-port", required_argument, 0, 'P'},
        {"no-control", no_argument, 0, 'N'},
        {"autostart", no_argument, 0, 'A'},
        {"help", no_argument, 0, 'H'},
        {0, 0, 0, 0}};

    int c;
    while ((c = getopt_long(argc, argv, "h:p:f:r:g:d:C:P:NAH", opts, NULL)) != -1) {
        switch (c) {
        case 'h':
            host = optarg;
            break;
        case 'p':
            data_port = atoi(optarg);
            break;
        case 'f':
            center_frequency = strtoull(optarg, NULL, 10);
            break;
        case 'r':
            sample_rate = (uint32_t)strtoul(optarg, NULL, 10);
            break;
        case 'g':
            gain_arg = optarg;
            break;
        case 'd':
            device_index = atoi(optarg);
            break;
        case 'C':
            snprintf(control_host, sizeof(control_host), "%s", optarg);
            break;
        case 'P':
            control_port = atoi(optarg);
            break;
        case 'N':
            control_enabled = 0;
            break;
        case 'A':
            autostart = 1;
            break;
        case 'H':
            usage(stdout, argv[0]);
            return 0;
        default:
            usage(stderr, argv[0]);
            return 2;
        }
    }

    if (host == NULL) {
        usage(stderr, argv[0]);
        return 2;
    }
    snprintf(data_host, sizeof(data_host), "%s", host);

    if (strcmp(gain_arg, "auto") == 0) {
        gain_auto = 1;
        snprintf(gain_text, sizeof(gain_text), "\"auto\"");
    } else {
        gain_auto = 0;
        gain_db = strtod(gain_arg, NULL);
        snprintf(gain_text, sizeof(gain_text), "%.1f", gain_db);
    }
    streaming = autostart ? 1 : 0;

    sockfd = socket(AF_INET, SOCK_DGRAM, 0);
    if (sockfd < 0) {
        perror("socket");
        return 1;
    }

    memset(&destination, 0, sizeof(destination));
    destination.sin_family = AF_INET;
    destination.sin_port = htons((uint16_t)data_port);
    if (inet_pton(AF_INET, host, &destination.sin_addr) != 1) {
        fprintf(stderr, "Invalid destination IP: %s\n", host);
        return 2;
    }

    int rc = rtlsdr_open(&device, (uint32_t)device_index);
    if (rc < 0) {
        fprintf(stderr, "rtlsdr_open failed: %d\n", rc);
        return 1;
    }

    if ((rc = rtlsdr_set_center_freq(device, (uint32_t)center_frequency)) < 0) {
        fprintf(stderr, "warning: set center frequency failed: %d\n", rc);
    }
    if ((rc = rtlsdr_set_sample_rate(device, sample_rate)) < 0) {
        fprintf(stderr, "warning: set sample rate failed: %d\n", rc);
    }
    apply_gain();
    rtlsdr_reset_buffer(device);

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    /* A control client that disappears mid-response must not take the daemon
     * down with it: the response write would raise SIGPIPE and kill us. */
    signal(SIGPIPE, SIG_IGN);

    fprintf(stderr,
            "rfstreamd: RTL-SDR -> udp://%s:%d fc=%" PRIu64 " Hz fs=%" PRIu32
            " S/s gain=%s CU8 streaming=%s\n",
            host, data_port, center_frequency, sample_rate, gain_arg,
            streaming ? "yes" : "no (waiting for a control start)");

    pthread_t control_thread;
    int control_started = 0;
    if (control_enabled) {
        if (pthread_create(&control_thread, NULL, control_worker, NULL) != 0) {
            perror("pthread_create");
            control_enabled = 0;
        } else {
            control_started = 1;
        }
    }

    /* A signal handler may only set a flag, and cancelling from it is not
     * async-signal-safe, so the read loop runs in reader_worker and main waits
     * here before cancelling the transfers. */
    pthread_t reader_thread;
    int reader_started = 0;
    if (pthread_create(&reader_thread, NULL, reader_worker, NULL) != 0) {
        perror("pthread_create");
        running = 0;
    } else {
        reader_started = 1;
    }
    const struct timespec poll_interval = {0, SHUTDOWN_POLL_NS};
    while (running) {
        nanosleep(&poll_interval, NULL);
    }

    if (reader_started) {
        /* Cancel only when a signal asked for it.  When the read loop dies on
         * its own, librtlsdr has already cancelled the transfers from inside
         * its callback, and cancelling a second time races with that teardown:
         * libusb aborts on `usbi_mutex_lock` and the daemon dies on SIGABRT. */
        if (shutdown_requested) {
            rtlsdr_cancel_async(device);
        }
        pthread_join(reader_thread, NULL);
    }
    if (control_started) {
        pthread_join(control_thread, NULL);
    }
    rtlsdr_close(device);
    close(sockfd);
    /* A clean stop is what the unit asks for; anything else means the read loop
     * lost the device, so report failure and let systemd bring us back. */
    return shutdown_requested ? 0 : 3;
}
