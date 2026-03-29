#include "SortPlugin.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

using namespace nvinfer1;
using namespace nvinfer1::plugin;

namespace {
    const char* PLUGIN_VERSION{"1"};
    const char* PLUGIN_NAME{"Sort"};
} // namespace


// 声明 kernel 函数
extern size_t getArgSortWorkspaceSize(int N);
extern int launchArgSort(const int32_t*, int32_t*, void*, int, cudaStream_t);

// 统计元素数
static int countElements(const Dims& d) {
    int n = 1;
    for (int i = 0; i < d.nbDims; i++) n *= d.d[i];
    return n;
}


// ============ Plugin ============

SortPlugin::SortPlugin(const void* data, size_t length) {}
SortPlugin::SortPlugin() {} 
SortPlugin::~SortPlugin() {}

IPluginV2DynamicExt* SortPlugin::clone() const noexcept {
    auto* p = new SortPlugin();
    p->setPluginNamespace(mNs.c_str());
    return p;
}


// 输出形状 = 输入形状
DimsExprs SortPlugin::getOutputDimensions(
    int, const DimsExprs* inputs, int, IExprBuilder&) noexcept
{
    return inputs[0];
}


DataType SortPlugin::getOutputDataType(
    int, const DataType*, int) const noexcept
{
    return DataType::kINT32;
}

bool SortPlugin::supportsFormatCombination(
    int pos, const PluginTensorDesc* inOut, int, int) noexcept
{
    return inOut[pos].type == DataType::kINT32 &&
           inOut[pos].format == TensorFormat::kLINEAR;
}

size_t SortPlugin::getWorkspaceSize(
    const PluginTensorDesc* inputs, int, const PluginTensorDesc*, int) const noexcept
{
    int N = countElements(inputs[0].dims);
    return getArgSortWorkspaceSize(N);
}

int SortPlugin::enqueue(
    const PluginTensorDesc* inputDesc, const PluginTensorDesc*,
    const void* const* inputs, void* const* outputs,
    void* workspace, cudaStream_t stream) noexcept
{
    int N = countElements(inputDesc[0].dims);
    return launchArgSort(
        static_cast<const int32_t*>(inputs[0]),
        static_cast<int32_t*>(outputs[0]),
        workspace, N, stream);
}

// ============ Creator ============

SortPluginCreator::SortPluginCreator() {}

IPluginV2* SortPluginCreator::createPlugin(
    const char*, const PluginFieldCollection*) noexcept
{
    return new SortPlugin();
}

IPluginV2* SortPluginCreator::deserializePlugin(
    const char*, const void* data, size_t len) noexcept
{
    return new SortPlugin(data, len);
}

REGISTER_TENSORRT_PLUGIN(SortPluginCreator);
