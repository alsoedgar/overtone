#ifndef OVT_ML_SERIALIZATION_H_
#define OVT_ML_SERIALIZATION_H_


#include <string>
#include <vector>

#include "overtone/ml/tensor.h"

namespace overtone::ml {

// Binary format ("OVTMLW01", little-endian):
//   8-byte magic, uint32 version (1), uint32 param_count, followed per param by
//   uint32 name_len, raw name bytes, 4 x int32 NCHW shape, and float32 weights.
void SaveWeights(const std::string& path,
                 const std::vector<Parameter*>& params);

// Validates magic, version, parameter count, names, and NCHW shapes before
// updating parameter data in place.
void LoadWeights(const std::string& path, std::vector<Parameter*>& params);

}  // namespace overtone::ml

#endif  // OVT_ML_SERIALIZATION_H_
