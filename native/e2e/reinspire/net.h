// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Minimal TCP socket, CLI and JSONL helpers for ReInsPIRe network client/server split
// (network contract: raw protocol bytes only on the wire, TCP_NODELAY,
// local monotonic nanosecond timestamps in local JSONL logs).
#pragma once

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace palette_e2e {

inline int64_t NowNs(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

inline void SplitHostPort(const std::string& addr, std::string* host, std::string* port) {
  const size_t colon = addr.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= addr.size()) {
    throw std::runtime_error("invalid host:port address: " + addr);
  }
  std::string h = addr.substr(0, colon);
  if (h.size() >= 2 && h.front() == '[' && h.back() == ']') {
    h = h.substr(1, h.size() - 2);
  }
  *host = std::move(h);
  *port = addr.substr(colon + 1);
}

inline void SetTcpNoDelay(int fd) {
  int one = 1;
  if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
    throw std::runtime_error(std::string("setsockopt(TCP_NODELAY) failed: ") +
                             std::strerror(errno));
  }
}

class TcpSocket {
 public:
  TcpSocket() = default;
  explicit TcpSocket(int fd) : fd_(fd) {}
  TcpSocket(const TcpSocket&) = delete;
  TcpSocket& operator=(const TcpSocket&) = delete;
  TcpSocket(TcpSocket&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
  TcpSocket& operator=(TcpSocket&& other) noexcept {
    if (this != &other) {
      Close();
      fd_ = other.fd_;
      other.fd_ = -1;
    }
    return *this;
  }
  ~TcpSocket() { Close(); }

  void Close() {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  void SendAllTimed(const void* data, size_t len,
                    std::chrono::steady_clock::time_point start,
                    int64_t* send_start_ns, int64_t* send_end_ns) {
    const char* ptr = static_cast<const char*>(data);
    size_t sent = 0;
    *send_start_ns = NowNs(start);
    while (sent < len) {
      const ssize_t n = ::send(fd_, ptr + sent, len - sent, MSG_NOSIGNAL);
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("socket send failed: ") + std::strerror(errno));
      }
      if (n == 0) {
        throw std::runtime_error("socket send returned 0");
      }
      sent += static_cast<size_t>(n);
    }
    *send_end_ns = NowNs(start);
  }

  // Reads exactly `len` bytes. Returns false on clean EOF before the first byte
  // arrives; records `recv_start_ns` when the first byte arrives and
  // `recv_end_ns` when all `len` bytes have been read.
  bool RecvExactTimed(void* data, size_t len,
                      std::chrono::steady_clock::time_point start,
                      int64_t* recv_start_ns, int64_t* recv_end_ns) {
    if (len == 0) {
      *recv_start_ns = NowNs(start);
      *recv_end_ns = *recv_start_ns;
      return true;
    }
    char* ptr = static_cast<char*>(data);
    for (;;) {
      const ssize_t n = ::recv(fd_, ptr, 1, 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("socket recv failed: ") + std::strerror(errno));
      }
      if (n == 0) {
        return false;  // Clean EOF before message start.
      }
      break;
    }
    *recv_start_ns = NowNs(start);
    size_t got = 1;
    while (got < len) {
      const ssize_t n = ::recv(fd_, ptr + got, len - got, 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("socket recv failed: ") + std::strerror(errno));
      }
      if (n == 0) {
        throw std::runtime_error("unexpected EOF while reading fixed-size protocol message");
      }
      got += static_cast<size_t>(n);
    }
    *recv_end_ns = NowNs(start);
    return true;
  }

 private:
  int fd_ = -1;
};

class TcpListener {
 public:
  explicit TcpListener(const std::string& listen_addr) {
    std::string host, port;
    SplitHostPort(listen_addr, &host, &port);
    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo* res = nullptr;
    const int rc = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (rc != 0 || !res) {
      throw std::runtime_error(std::string("getaddrinfo failed for ") + listen_addr + ": " +
                               ::gai_strerror(rc));
    }
    int last_err = 0;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
      const int fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
      if (fd < 0) {
        last_err = errno;
        continue;
      }
      int one = 1;
      ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
      if (::bind(fd, p->ai_addr, p->ai_addrlen) == 0 && ::listen(fd, 16) == 0) {
        fd_ = fd;
        break;
      }
      last_err = errno;
      ::close(fd);
    }
    ::freeaddrinfo(res);
    if (fd_ < 0) {
      throw std::runtime_error(std::string("failed to bind/listen on ") + listen_addr + ": " +
                               std::strerror(last_err));
    }
    SetTcpNoDelay(fd_);
    struct sockaddr_storage ss {};
    socklen_t slen = sizeof(ss);
    if (::getsockname(fd_, reinterpret_cast<struct sockaddr*>(&ss), &slen) != 0) {
      const int err = errno;
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error(std::string("getsockname failed: ") + std::strerror(err));
    }
    char hbuf[NI_MAXHOST], sbuf[NI_MAXSERV];
    if (::getnameinfo(reinterpret_cast<struct sockaddr*>(&ss), slen, hbuf, sizeof(hbuf), sbuf,
                      sizeof(sbuf), NI_NUMERICHOST | NI_NUMERICSERV) != 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("getnameinfo failed on bound socket");
    }
    bound_addr_ = std::string(hbuf) + ":" + std::string(sbuf);
  }

  TcpListener(const TcpListener&) = delete;
  TcpListener& operator=(const TcpListener&) = delete;
  ~TcpListener() {
    if (fd_ >= 0) ::close(fd_);
  }

  const std::string& bound_addr() const { return bound_addr_; }

  TcpSocket Accept() {
    for (;;) {
      const int cfd = ::accept(fd_, nullptr, nullptr);
      if (cfd < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("accept failed: ") + std::strerror(errno));
      }
      SetTcpNoDelay(cfd);
      return TcpSocket(cfd);
    }
  }

 private:
  int fd_ = -1;
  std::string bound_addr_;
};

inline TcpSocket ConnectTcp(const std::string& connect_addr) {
  std::string host, port;
  SplitHostPort(connect_addr, &host, &port);
  struct addrinfo hints {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo* res = nullptr;
  const int rc = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
  if (rc != 0 || !res) {
    throw std::runtime_error(std::string("getaddrinfo failed for ") + connect_addr + ": " +
                             ::gai_strerror(rc));
  }
  int fd = -1;
  int last_err = 0;
  for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
    const int candidate = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (candidate < 0) {
      last_err = errno;
      continue;
    }
    SetTcpNoDelay(candidate);
    if (::connect(candidate, p->ai_addr, p->ai_addrlen) == 0) {
      fd = candidate;
      break;
    }
    last_err = errno;
    ::close(candidate);
  }
  ::freeaddrinfo(res);
  if (fd < 0) {
    throw std::runtime_error(std::string("failed to connect to ") + connect_addr + ": " +
                             std::strerror(last_err));
  }
  return TcpSocket(fd);
}

// JSON number (%.9g, round-trips float32), or null when not finite.
inline void PutFloat(std::string* s, double v) {
  if (!std::isfinite(v)) {
    *s += "null";
    return;
  }
  char buf[48];
  std::snprintf(buf, sizeof buf, "%.9g", v);
  *s += buf;
}

// JSON member `,"name":[v0,...]` (leading comma).
template <class T>
void PutList(std::string* s, const char* name, const T* v, size_t n) {
  *s += ",\"";
  *s += name;
  *s += "\":[";
  for (size_t i = 0; i < n; ++i) {
    if (i) *s += ",";
    if constexpr (std::is_floating_point_v<T>) {
      PutFloat(s, v[i]);
    } else {
      *s += std::to_string(v[i]);
    }
  }
  *s += "]";
}

// JSON members `,"client_state_bytes":N,"client_state":{"array":bytes,...}` of the
// stored bytes of each client-state array.
inline std::string StateFields(const std::vector<std::pair<std::string, uint64_t>>& state) {
  uint64_t total = 0;
  std::string parts;
  for (const auto& [name, bytes] : state) {
    total += bytes;
    parts += (parts.empty() ? "\"" : ",\"") + name + "\":" + std::to_string(bytes);
  }
  return ",\"client_state_bytes\":" + std::to_string(total) + ",\"client_state\":{" + parts + "}";
}

// `--name VALUE` / `--name=VALUE` flags. Every name in `required` must appear
// and only names in `required` or `optional` are accepted; throws `usage` else.
inline std::map<std::string, std::string> ParseFlags(int argc, char** argv, const char* usage,
                                                     std::initializer_list<const char*> required,
                                                     std::initializer_list<const char*> optional) {
  std::map<std::string, std::string> out;
  auto known = [&](const std::string& name) {
    for (const auto* list : {&required, &optional})
      for (const char* n : *list)
        if (name == n) return true;
    return false;
  };
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const size_t eq = arg.find('=');
    const std::string name = arg.substr(0, eq);
    if (name.size() < 3 || name.compare(0, 2, "--") != 0 || !known(name.substr(2)) ||
        out.count(name.substr(2))) {
      throw std::runtime_error(usage);
    }
    if (eq == std::string::npos && i + 1 >= argc) throw std::runtime_error(usage);
    std::string value = eq == std::string::npos ? argv[++i] : arg.substr(eq + 1);
    if (value.empty()) throw std::runtime_error(usage);
    out[name.substr(2)] = std::move(value);
  }
  for (const char* n : required)
    if (!out.count(n)) throw std::runtime_error(usage);
  return out;
}

// Non-negative decimal integer flag value (throws `usage` otherwise).
inline size_t ParseCount(const std::string& v, const char* usage) {
  if (v.empty() || v.size() > 18) throw std::runtime_error(usage);
  for (unsigned char ch : v) {
    if (ch < '0' || ch > '9') throw std::runtime_error(usage);
  }
  return static_cast<size_t>(std::stoull(v));
}

// --bundle-rows: logical rows per physical PIR row (default 1; 0 = ChooseBundleFactor).
inline size_t BundleRowsFlag(const std::map<std::string, std::string>& flags, const char* usage) {
  const auto it = flags.find("bundle-rows");
  return it == flags.end() ? 1 : ParseCount(it->second, usage);
}

struct ServerArgs {
  std::string listen_addr, workload_path, log_path;
  size_t bundle_rows = 1;
};

inline ServerArgs ParseServerArgs(int argc, char** argv) {
  static const char* kUsage =
      "usage: pal-inspire-server --listen HOST:PORT --workload WORKLOAD.bin "
      "--log SERVER.jsonl [--bundle-rows N]";
  const auto f = ParseFlags(argc, argv, kUsage, {"listen", "workload", "log"}, {"bundle-rows"});
  return {f.at("listen"), f.at("workload"), f.at("log"), BundleRowsFlag(f, kUsage)};
}

}  // namespace palette_e2e
