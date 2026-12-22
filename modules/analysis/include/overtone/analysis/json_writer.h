#ifndef OVT_ANALYSIS_JSON_WRITER_H_
#define OVT_ANALYSIS_JSON_WRITER_H_

#include "overtone/analysis/types.h"

#include <string>

namespace overtone::analysis {

std::string EscapeJsonString(const std::string& input);
std::string SnapshotToJson(const AnalysisSnapshot& snapshot);

}  // namespace overtone::analysis

#endif  // OVT_ANALYSIS_JSON_WRITER_H_
