#pragma once
// Built-in zero-dependency Web Studio GUI for vx serve (VoltaXceed / AmpereXceed / CUDAXceed).
// Served locally from memory with strict CSP and zero external network dependencies.
#include <string_view>

namespace vx::serve {

// Complete single-page HTML5 application for GET /ui, GET /studio, and browser GET / (Accept: text/html).
std::string_view webui_html();

// Inline SVG brand icon for GET /favicon.svg.
std::string_view webui_favicon_svg();

}  // namespace vx::serve
