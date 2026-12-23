#ifndef OVT_ANALYSIS_JSON_WRITER_H_
#define OVT_ANALYSIS_JSON_WRITER_H_


#include <iosfwd>
#include <string>

#include "overtone/analysis/types.h"

namespace overtone::analysis {

class LiveAnalyzer;

std::string EscapeJsonString(const std::string& input);
void AppendPipelineProviders(std::ostream& out, const LiveAnalyzer& analyzer);
std::string SnapshotToJson(const AnalysisSnapshot& snapshot);
std::string FullScoreToJson(const LiveAnalyzer& analyzer);

}  // namespace overtone::analysis

#endif  // OVT_ANALYSIS_JSON_WRITER_H_
