#ifndef PLUGIN_UTILS_H
#define PLUGIN_UTILS_H

#include <NvInfer.h>
#include <cstring>

namespace nvinfer1 {
namespace plugin {

// 序列化/反序列化辅助函数
template <typename T>
void write(char*& buffer, const T& val)
{
    std::memcpy(buffer, &val, sizeof(T));
    buffer += sizeof(T);
}

template <typename T>
T read(const char*& buffer)
{
    T val;
    std::memcpy(&val, buffer, sizeof(T));
    buffer += sizeof(T);
    return val;
}

} // namespace plugin
} // namespace nvinfer1

#endif // PLUGIN_UTILS_H