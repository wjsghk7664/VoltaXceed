#pragma once
// Internal entry for the existing vx-spec caller. No additional control protocol.
#include <map>
#include "spec/spec_engine.h"
namespace vx::spec::internal {
std::unique_ptr<SpecEngine> make_pipeline_spec(const gguf::ModelFiles&, const model::ModelBinding&,
                                              gpu::Config, SpecConfig, const std::map<std::string,std::string>&);
multi::MultiEngine* pipeline_of(SpecEngine&);
}
