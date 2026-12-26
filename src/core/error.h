#pragma once
// Errors on start-up paths (loading, probing, planning) are exceptions; the decode loop never throws.
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace vx {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct RequestError : Error {
  int slot = -1;
  int http_status = 400;
  RequestError(int slot_, std::string msg, int status = 400)
      : Error(std::move(msg)), slot(slot_), http_status(status) {}
};

struct ResourceExhaustedError : RequestError {
  ResourceExhaustedError(int slot_, std::string msg)
      : RequestError(slot_, std::move(msg), 503) {}
};

struct DeviceFaultError : Error {
  int device = -1;
  DeviceFaultError(int dev_, std::string msg)
      : Error(std::move(msg)), device(dev_) {}
};

#ifndef VX_KV_INVALIDATED_ERROR_DEFINED
#define VX_KV_INVALIDATED_ERROR_DEFINED 1
struct KvInvalidatedError : Error {
  using Error::Error;
};

template <class... A>
[[noreturn]] inline void fail_kv_invalidated(std::format_string<A...> fmt, A&&... a) {
  throw KvInvalidatedError(std::format(fmt, std::forward<A>(a)...));
}
#endif

template <class... A>
[[noreturn]] inline void fail(std::format_string<A...> fmt, A&&... a) {
  throw Error(std::format(fmt, std::forward<A>(a)...));
}

template <class... A>
[[noreturn]] inline void fail_request(int slot, std::format_string<A...> fmt, A&&... a) {
  throw RequestError(slot, std::format(fmt, std::forward<A>(a)...), 400);
}

template <class... A>
[[noreturn]] inline void fail_resource(int slot, std::format_string<A...> fmt, A&&... a) {
  throw ResourceExhaustedError(slot, std::format(fmt, std::forward<A>(a)...));
}

template <class... A>
[[noreturn]] inline void fail_device(int dev, std::format_string<A...> fmt, A&&... a) {
  throw DeviceFaultError(dev, std::format(fmt, std::forward<A>(a)...));
}

}  // namespace vx
