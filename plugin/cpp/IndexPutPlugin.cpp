#include "IndexPutPlugin.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

using namespace nvinfer1;
using namespace nvinfer1::plugin;

namespace {
    const char* PLUGIN_VERSION{"1"};
    const char* PLUGIN_NAME{"IndexPut"};
} // namespace

// ── CUDA 核函数声明 ─────────────────────────────────────────
extern "C" void indexPutCUDA(
    const float*    x,
    const int32_t*  geom_feats,
    const float*    final_in,
    float*          output,
    int32_t N, int32_t C,
    int32_t B, int32_t Z,
    int32_t X, int32_t Y,
    cudaStream_t stream);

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

IndexPutPlugin::IndexPutPlugin()
    : mNamespace("")
    , mDataType(DataType::kFLOAT)
    , mN(0), mC(0), mB(0), mZ(0), mX(0), mY(0)
{}

IndexPutPlugin::IndexPutPlugin(const void* data, size_t length)
{
    const char* d = static_cast<const char*>(data);
    const char* const start = d;

    mDataType = readBuf<DataType>(d);
    mN  = readBuf<int32_t>(d);
    mC  = readBuf<int32_t>(d);
    mB  = readBuf<int32_t>(d);
    mZ  = readBuf<int32_t>(d);
    mX  = readBuf<int32_t>(d);
    mY  = readBuf<int32_t>(d);

    if (static_cast<size_t>(d - start) != length) {
        std::cerr << "[IndexPutPlugin] deserialize size mismatch: "
                  << (d - start) << " vs " << length << "\n";
    }
}

IndexPutPlugin::~IndexPutPlugin() { terminate(); }

IPluginV2DynamicExt* IndexPutPlugin::clone() const noexcept
{
    size_t sz = getSerializationSize();
    std::vector<char> buf(sz);
    serialize(buf.data());

    auto* p = new IndexPutPlugin(buf.data(), sz);
    p->setPluginNamespace(mNamespace.c_str());
    return p;
}

DimsExprs IndexPutPlugin::getOutputDimensions(
    int32_t outputIndex,
    const DimsExprs* inputs,
    int32_t nbInputs,
    IExprBuilder& exprBuilder) noexcept
{
    //   inputs[0] = x          [N, C]
    //   inputs[1] = geom_feats [N, 4]
    //   inputs[2] = final      [B, C, Z, X, Y]  ← 输出形状与此一致

    assert(outputIndex == 0 && nbInputs == 3);
    return inputs[2];
}

bool IndexPutPlugin::supportsFormatCombination(
    int32_t pos,
    const PluginTensorDesc* inOut,
    int32_t nbInputs,
    int32_t nbOutputs) noexcept
{
    //   pos 0 → x           [N, C]        FLOAT  LINEAR
    //   pos 1 → geom_feats  [N, 4]        INT32  LINEAR
    //   pos 2 → final       [B,C,Z,X,Y]   FLOAT  LINEAR
    //   pos 3 → output      [B,C,Z,X,Y]   FLOAT  LINEAR

    assert(nbInputs == 3 && nbOutputs == 1);
    const auto& desc = inOut[pos];

    // 所有张量必须是 LINEAR 格式
    if (desc.format != TensorFormat::kLINEAR) {
        return false;
    }

    switch (pos) {
        case 0:  // x: FLOAT
            return desc.type == DataType::kFLOAT;

        case 1:  // geom_feats: INT32
            return desc.type == DataType::kINT32;

        case 2:  // final: FLOAT
            return desc.type == DataType::kFLOAT;

        case 3:  // output: FLOAT
            return desc.type == DataType::kFLOAT;

        default:
            return false;
    }
}

void IndexPutPlugin::configurePlugin(
    const DynamicPluginTensorDesc* in,
    int32_t nbInputs,
    const DynamicPluginTensorDesc* out,
    int32_t nbOutputs) noexcept
{
    assert(nbInputs == 3 && nbOutputs == 1);

    //   inputs[0] = x          [N, C]       FLOAT  ← 从这里取 N, C
    //   inputs[1] = geom_feats [N, 4]       INT32
    //   inputs[2] = final      [B,C,Z,X,Y]  FLOAT  ← 从这里取 B,Z,X,Y

    // 从 x (inputs[0]) 提取 [N, C]
    const Dims& xdims = in[0].desc.dims;
    if (xdims.nbDims >= 2) {
        mN = xdims.d[0];   // N: 有效点数（可能是 -1 动态）
        mC = xdims.d[1];   // C: 通道数
    }

    // 从 final (inputs[2]) 提取 [B, C, Z, X, Y]
    const Dims& fd = in[2].desc.dims;
    if (fd.nbDims == 5) {
        mB = fd.d[0];  // B
        mZ = fd.d[2];  // Z ≈ 1
        mX = fd.d[3];  // X ≈ 200
        mY = fd.d[4];  // Y ≈ 200
    }

    mDataType = in[0].desc.type;

    // 确认输出格式
    if (out[0].desc.type != DataType::kFLOAT ||
        out[0].desc.format != TensorFormat::kLINEAR) {
    }
}

size_t IndexPutPlugin::getWorkspaceSize(
    const PluginTensorDesc*, int32_t,
    const PluginTensorDesc*, int32_t) const noexcept
{
    return 0;
}

int32_t IndexPutPlugin::enqueue(
    const PluginTensorDesc* inputDesc,
    const PluginTensorDesc* outputDesc,
    const void* const* inputs,
    void* const* outputs,
    void* /*workspace*/,
    cudaStream_t stream) noexcept
{
    try {
        //   inputs[0] = x           FLOAT  [N, C]
        //   inputs[1] = geom_feats  INT32  [N, 4]
        //   inputs[2] = final       FLOAT  [B,C,Z,X,Y]
        
        const float*   x          = static_cast<const float*>  (inputs[0]);
        const int32_t* geom_feats = static_cast<const int32_t*>(inputs[1]);
        const float*   final_in   = static_cast<const float*>  (inputs[2]);
        float*         output     = static_cast<float*>        (outputs[0]);

        // 从 x (inputDesc[0]) 读取 [N, C]
        const int32_t N = inputDesc[0].dims.d[0];
        const int32_t C = inputDesc[0].dims.d[1];

        // 从 output (outputDesc[0]) 读取 [B, C, Z, X, Y]
        const Dims& od = outputDesc[0].dims;
        assert(od.nbDims == 5);
        const int32_t B = od.d[0];
        const int32_t Z = od.d[2];
        const int32_t X = od.d[3];
        const int32_t Y = od.d[4];

        // 调用 CUDA kernel
        indexPutCUDA(
            x, geom_feats, final_in, output,
            N, C, B, Z, X, Y,
            stream
        );

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[IndexPutPlugin::enqueue] " << e.what() << "\n";
        return -1;
    }
}

// ── IPluginV2 基础 ───────────────────────────────────────────

const char* IndexPutPlugin::getPluginType()    const noexcept { return PLUGIN_NAME; }
const char* IndexPutPlugin::getPluginVersion() const noexcept { return PLUGIN_VERSION; }
int32_t     IndexPutPlugin::getNbOutputs()     const noexcept { return 1; }
int32_t     IndexPutPlugin::initialize()              noexcept { return 0; }
void        IndexPutPlugin::terminate()               noexcept {}
void        IndexPutPlugin::destroy()                 noexcept { delete this; }

void IndexPutPlugin::setPluginNamespace(const char* ns) noexcept {
    mNamespace = (ns != nullptr) ? ns : "";
}
const char* IndexPutPlugin::getPluginNamespace() const noexcept {
    return mNamespace.c_str();
}

// ── 序列化 ───────────────────────────────────────────────────

size_t IndexPutPlugin::getSerializationSize() const noexcept {
    // DataType(4) + N(4) + C(4) + B(4) + Z(4) + X(4) + Y(4) = 28 bytes
    return sizeof(DataType) + 6 * sizeof(int32_t);
}

void IndexPutPlugin::serialize(void* buffer) const noexcept {
    char* d = static_cast<char*>(buffer);
    const char* const start = d;

    writeBuf(d, mDataType);
    writeBuf(d, mN);
    writeBuf(d, mC);
    writeBuf(d, mB);
    writeBuf(d, mZ);
    writeBuf(d, mX);
    writeBuf(d, mY);

    assert(d == start + getSerializationSize());
}

// ── IPluginV2Ext ─────────────────────────────────────────────

DataType IndexPutPlugin::getOutputDataType(
    int32_t index,
    const nvinfer1::DataType* /*inputTypes*/,
    int32_t /*nbInputs*/) const noexcept
{
    assert(index == 0);
    // 输出永远是 FLOAT，不受 INT32 输入影响
    return DataType::kFLOAT;
}

// ============================================================
// IndexPutPluginCreator
// ============================================================

PluginFieldCollection         IndexPutPluginCreator::mFC{};
std::vector<PluginField>      IndexPutPluginCreator::mPluginAttributes;

IndexPutPluginCreator::IndexPutPluginCreator() {
    mPluginAttributes.clear();
    mFC.nbFields = 0;
    mFC.fields   = nullptr;
}

const char* IndexPutPluginCreator::getPluginName()    const noexcept { return PLUGIN_NAME; }
const char* IndexPutPluginCreator::getPluginVersion() const noexcept { return PLUGIN_VERSION; }
const PluginFieldCollection* IndexPutPluginCreator::getFieldNames() noexcept { return &mFC; }

IPluginV2* IndexPutPluginCreator::createPlugin(
    const char* /*name*/,
    const PluginFieldCollection* /*fc*/) noexcept
{
    auto* p = new IndexPutPlugin();
    p->setPluginNamespace(mNamespace.c_str());
    return p;
}

IPluginV2* IndexPutPluginCreator::deserializePlugin(
    const char* /*name*/,
    const void* serialData,
    size_t serialLength) noexcept
{
    auto* p = new IndexPutPlugin(serialData, serialLength);
    p->setPluginNamespace(mNamespace.c_str());
    return p;
}

void IndexPutPluginCreator::setPluginNamespace(const char* ns) noexcept {
    mNamespace = (ns != nullptr) ? ns : "";
}
const char* IndexPutPluginCreator::getPluginNamespace() const noexcept {
    return mNamespace.c_str();
}

REGISTER_TENSORRT_PLUGIN(IndexPutPluginCreator);
