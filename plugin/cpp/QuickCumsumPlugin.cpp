#include "QuickCumsumPlugin.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

using namespace nvinfer1;
using namespace nvinfer1::plugin;

namespace {
    const char* PLUGIN_VERSION{"1"};
    const char* PLUGIN_NAME{"QuickCumsum"};
} // namespace

// ── CUDA 函数声明 ────────────────────────────────────────────
extern "C" size_t getQuickCumsumWorkspaceSize(int32_t N, int32_t C);

// 返回值 = M（实际输出行数）
extern "C" int32_t quickCumsumCUDA(
    const float*    x,
    const int32_t*  geom_feats,
    const int32_t*  ranks,
    float*          x_out,
    int32_t*        geom_out,
    void*           workspace,
    size_t          workspace_size,
    int32_t         N,
    int32_t         C,
    cudaStream_t    stream);

// ── 序列化工具 ───────────────────────────────────────────────
template<typename T>
static void writeBuf(char*& buf, const T& val) {
    std::memcpy(buf, &val, sizeof(T));
    buf += sizeof(T);
}
template<typename T>
static T readBuf(const char*& buf) {
    T val;
    std::memcpy(&val, buf, sizeof(T));
    buf += sizeof(T);
    return val;
}

// ── 构造函数 ────────────────────────────────────────────────

QuickCumsumPlugin::QuickCumsumPlugin()
    : mNamespace("")
    , mDataType(DataType::kFLOAT)
    , mN(0), mC(0), mOutN(0)
{}

QuickCumsumPlugin::QuickCumsumPlugin(const void* data, size_t length)
{
    const char* d = static_cast<const char*>(data);
    const char* const start = d;

    mDataType = readBuf<DataType>(d);
    mN        = readBuf<int32_t>(d);
    mC        = readBuf<int32_t>(d);
    mOutN     = readBuf<int32_t>(d);

    if (static_cast<size_t>(d - start) != length) {
        std::cerr << "[QuickCumsumPlugin] deserialize size mismatch: "
                  << (d - start) << " vs " << length << "\n";
    }
}

QuickCumsumPlugin::~QuickCumsumPlugin() { terminate(); }

// ── IPluginV2DynamicExt ──────────────────────────────────────

IPluginV2DynamicExt* QuickCumsumPlugin::clone() const noexcept
{
    size_t sz = getSerializationSize();
    std::vector<char> buf(sz);
    serialize(buf.data());

    auto* p = new QuickCumsumPlugin(buf.data(), sz);
    p->setPluginNamespace(mNamespace.c_str());
    return p;
}

DimsExprs QuickCumsumPlugin::getOutputDimensions(
    int32_t outputIndex,
    const DimsExprs* inputs,
    int32_t nbInputs,
    IExprBuilder& exprBuilder) noexcept
{
    // 输入:
    //   inputs[0] = x          [N, C]
    //   inputs[1] = geom_feats [N, 4]
    //   inputs[2] = ranks      [N]
    //
    // 输出（声明为最大尺寸 N，实际有效行数 M ≤ N）:
    //   output[0] = x_out      [N, C]
    //   output[1] = geom_out   [N, 4]

    assert(outputIndex >= 0 && outputIndex < 2);
    assert(nbInputs == 3);

    DimsExprs outDim;
    outDim.nbDims = 2;
    outDim.d[0] = inputs[0].d[0]; // N（上限）

    if (outputIndex == 0) {
        outDim.d[1] = inputs[0].d[1]; // C
    } else {
        outDim.d[1] = exprBuilder.constant(4);
    }
    return outDim;
}

bool QuickCumsumPlugin::supportsFormatCombination(
    int32_t pos,
    const PluginTensorDesc* inOut,
    int32_t nbInputs,
    int32_t nbOutputs) noexcept
{
    //   pos 0 → x          FLOAT  LINEAR
    //   pos 1 → geom_feats INT32  LINEAR
    //   pos 2 → ranks      INT32  LINEAR
    //   pos 3 → x_out      FLOAT  LINEAR
    //   pos 4 → geom_out   INT32  LINEAR

    assert(nbInputs == 3 && nbOutputs == 2);
    const auto& desc = inOut[pos];

    if (desc.format != TensorFormat::kLINEAR) return false;

    switch (pos) {
        case 0: return desc.type == DataType::kFLOAT;
        case 1: return desc.type == DataType::kINT32;
        case 2: return desc.type == DataType::kINT32;
        case 3: return desc.type == DataType::kFLOAT;
        case 4: return desc.type == DataType::kINT32;
        default: return false;
    }
}

void QuickCumsumPlugin::configurePlugin(
    const DynamicPluginTensorDesc* in,
    int32_t nbInputs,
    const DynamicPluginTensorDesc* out,
    int32_t nbOutputs) noexcept
{
    assert(nbInputs == 3 && nbOutputs == 2);

    mN        = in[0].desc.dims.d[0];
    mC        = in[0].desc.dims.d[1];
    mDataType = in[0].desc.type;
    mOutN     = mN; // 上限
}

size_t QuickCumsumPlugin::getWorkspaceSize(
    const PluginTensorDesc* inputs,
    int32_t nbInputs,
    const PluginTensorDesc* outputs,
    int32_t nbOutputs) const noexcept
{
    assert(nbInputs == 3 && nbOutputs == 2);

    int32_t N = inputs[0].dims.d[0];
    int32_t C = inputs[0].dims.d[1];

    // 安全检查：动态维度可能为 -1
    if (N <= 0 || C <= 0) {
        // 用保守的最大值
        N = (N <= 0) ? 100000 : N;
        C = (C <= 0) ? 512    : C;
    }

    return getQuickCumsumWorkspaceSize(N, C);
}

int32_t QuickCumsumPlugin::enqueue(
    const PluginTensorDesc* inputDesc,
    const PluginTensorDesc* outputDesc,
    const void* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream) noexcept
{
    const float*   x          = static_cast<const float*>(inputs[0]);
    const int32_t* geom_feats = static_cast<const int32_t*>(inputs[1]);
    const int32_t* ranks      = static_cast<const int32_t*>(inputs[2]);

    float*   x_out    = static_cast<float*>(outputs[0]);
    int32_t* geom_out = static_cast<int32_t*>(outputs[1]);

    const int32_t N = inputDesc[0].dims.d[0];
    const int32_t C = inputDesc[0].dims.d[1];

    if (N <= 0 || C <= 0) return 0;

    // ── 零填充输出 ──────────────────────────────────────────
    // x_out 填 0（零特征不影响下游求和）
    cudaMemsetAsync(x_out, 0,
                    (size_t)N * C * sizeof(float), stream);
    // geom_out 填 0xFF → int32 值 = -1（标记无效位置）
    cudaMemsetAsync(geom_out, 0xFF,
                    (size_t)N * 4 * sizeof(int32_t), stream);

    // ── 调用 CUDA 核函数 ────────────────────────────────────
    size_t ws_size = getQuickCumsumWorkspaceSize(N, C);

    int32_t M = quickCumsumCUDA(
        x, geom_feats, ranks,
        x_out, geom_out,
        workspace, ws_size,
        N, C,
        stream);

    mOutN = M; // 缓存实际输出行数

    return 0;
}

// ── IPluginV2 基础 ───────────────────────────────────────────

const char* QuickCumsumPlugin::getPluginType()    const noexcept { return PLUGIN_NAME; }
const char* QuickCumsumPlugin::getPluginVersion() const noexcept { return PLUGIN_VERSION; }
int32_t     QuickCumsumPlugin::getNbOutputs()     const noexcept { return 2; }
int32_t     QuickCumsumPlugin::initialize()              noexcept { return 0; }
void        QuickCumsumPlugin::terminate()               noexcept {}
void        QuickCumsumPlugin::destroy()                 noexcept { delete this; }

void QuickCumsumPlugin::setPluginNamespace(const char* ns) noexcept {
    mNamespace = (ns != nullptr) ? ns : "";
}
const char* QuickCumsumPlugin::getPluginNamespace() const noexcept {
    return mNamespace.c_str();
}

// ── 序列化 ───────────────────────────────────────────────────

size_t QuickCumsumPlugin::getSerializationSize() const noexcept {
    return sizeof(DataType) + 3 * sizeof(int32_t); // 16 bytes
}

void QuickCumsumPlugin::serialize(void* buffer) const noexcept {
    char* d = static_cast<char*>(buffer);
    const char* const start = d;

    writeBuf(d, mDataType);
    writeBuf(d, mN);
    writeBuf(d, mC);
    writeBuf(d, mOutN);

    assert(d == start + getSerializationSize());
}

// ── IPluginV2Ext ─────────────────────────────────────────────

DataType QuickCumsumPlugin::getOutputDataType(
    int32_t index,
    const nvinfer1::DataType* inputTypes,
    int32_t nbInputs) const noexcept
{
    assert(index >= 0 && index < 2);
    return (index == 0) ? DataType::kFLOAT : DataType::kINT32;
}

// ============================================================
// Creator
// ============================================================

PluginFieldCollection    QuickCumsumPluginCreator::mFC{};
std::vector<PluginField> QuickCumsumPluginCreator::mPluginAttributes;

QuickCumsumPluginCreator::QuickCumsumPluginCreator() {
    mPluginAttributes.clear();
    mFC.nbFields = 0;
    mFC.fields   = nullptr;
}

const char* QuickCumsumPluginCreator::getPluginName()    const noexcept { return PLUGIN_NAME; }
const char* QuickCumsumPluginCreator::getPluginVersion() const noexcept { return PLUGIN_VERSION; }
const PluginFieldCollection* QuickCumsumPluginCreator::getFieldNames() noexcept { return &mFC; }

IPluginV2* QuickCumsumPluginCreator::createPlugin(
    const char* /*name*/,
    const PluginFieldCollection* /*fc*/) noexcept
{
    auto* p = new QuickCumsumPlugin();
    p->setPluginNamespace(mNamespace.c_str());
    return p;
}

IPluginV2* QuickCumsumPluginCreator::deserializePlugin(
    const char* /*name*/,
    const void* serialData,
    size_t serialLength) noexcept
{
    auto* p = new QuickCumsumPlugin(serialData, serialLength);
    p->setPluginNamespace(mNamespace.c_str());
    return p;
}

void QuickCumsumPluginCreator::setPluginNamespace(const char* ns) noexcept {
    mNamespace = (ns != nullptr) ? ns : "";
}
const char* QuickCumsumPluginCreator::getPluginNamespace() const noexcept {
    return mNamespace.c_str();
}

REGISTER_TENSORRT_PLUGIN(QuickCumsumPluginCreator);
