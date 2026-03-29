#include "MatrixInversePlugin.h"
#include "PluginUtils.h"
#include <cassert>
#include <cstring>

using namespace nvinfer1;
using namespace plugin;

namespace {
const char* MATRIX_INVERSE_PLUGIN_VERSION{"1"};
const char* MATRIX_INVERSE_PLUGIN_NAME{"MatrixInverse"};
}

// CUDA kernel声明
extern "C" void matrixInverseBatchedCUDA(
    const float* input, float* output, int batchSize, int matrixSize, cudaStream_t stream);

// 构造函数
MatrixInversePlugin::MatrixInversePlugin()
    : mNamespace("")
    , mDataType(DataType::kFLOAT)
    , mNumMatrices(0)
    , mMatrixSize(3)
{
}

MatrixInversePlugin::MatrixInversePlugin(const void* data, size_t length)
    : mNamespace("")
{
    const char* d = static_cast<const char*>(data);
    const char* a = d;
    
    mDataType = plugin::read<DataType>(d);
    mNumMatrices = plugin::read<int32_t>(d);
    mMatrixSize = plugin::read<int32_t>(d);
    
    assert(d == a + length);
}

MatrixInversePlugin::~MatrixInversePlugin()
{
    terminate()
    ;
}
IPluginV2DynamicExt* MatrixInversePlugin::clone() const noexcept
{
    MatrixInversePlugin* plugin = new MatrixInversePlugin();
    plugin->mDataType = this->mDataType;
    plugin->mNumMatrices = this->mNumMatrices;
    plugin->mMatrixSize = this->mMatrixSize;
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

DimsExprs MatrixInversePlugin::getOutputDimensions(
    int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept
{
    assert(outputIndex == 0 && nbInputs == 1);
    return inputs[0];
}

bool MatrixInversePlugin::supportsFormatCombination(
    int32_t pos, const PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    assert(nbInputs == 1 && nbOutputs == 1);
    assert(pos < nbInputs + nbOutputs);
    
    // 只支持 FP32 + Linear 格式
    const PluginTensorDesc& desc = inOut[pos];
    return (desc.type == DataType::kFLOAT) && (desc.format == TensorFormat::kLINEAR);
}

void MatrixInversePlugin::configurePlugin(
    const DynamicPluginTensorDesc* in, int32_t nbInputs,
    const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept
{
    assert(nbInputs == 1 && nbOutputs == 1);
    
    mDataType = in[0].desc.type;
    const auto& dims = in[0].desc.dims;
    int32_t totalSize = 1;
    for (int32_t i = 0; i < dims.nbDims; ++i) {
        totalSize *= dims.d[i];
    }
    mMatrixSize = 3;
    mNumMatrices = totalSize / (mMatrixSize * mMatrixSize);
}

size_t MatrixInversePlugin::getWorkspaceSize(
    const PluginTensorDesc* inputs, int32_t nbInputs,
    const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept
{
    // 为批量矩阵求逆分配工作空间
    return mNumMatrices * mMatrixSize * mMatrixSize * sizeof(float) * 2;
}

int32_t MatrixInversePlugin::enqueue(
    const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
    const void* const* inputs, void* const* outputs,
    void* workspace, cudaStream_t stream) noexcept
{
    const float* input = static_cast<const float*>(inputs[0]);
    float* output = static_cast<float*>(outputs[0]);
    
    // 调用CUDA kernel进行批量矩阵求逆
    matrixInverseBatchedCUDA(input, output, mNumMatrices, mMatrixSize, stream);
    
    return 0;
}

const char* MatrixInversePlugin::getPluginType() const noexcept
{
    return MATRIX_INVERSE_PLUGIN_NAME;
}

const char* MatrixInversePlugin::getPluginVersion() const noexcept
{
    return MATRIX_INVERSE_PLUGIN_VERSION;
}

int32_t MatrixInversePlugin::getNbOutputs() const noexcept
{
    return 1;
}

int32_t MatrixInversePlugin::initialize() noexcept
{
    return 0;
}

void MatrixInversePlugin::terminate() noexcept
{
}

size_t MatrixInversePlugin::getSerializationSize() const noexcept
{
    return sizeof(DataType) + sizeof(int32_t) * 2;
}

void MatrixInversePlugin::serialize(void* buffer) const noexcept
{
    char* d = static_cast<char*>(buffer);
    const char* a = d;
    
    plugin::write(d, mDataType);
    plugin::write(d, mNumMatrices);
    plugin::write(d, mMatrixSize);
    
    assert(d == a + getSerializationSize());
}

void MatrixInversePlugin::destroy() noexcept
{
    delete this;
}

void MatrixInversePlugin::setPluginNamespace(const char* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace;
}

const char* MatrixInversePlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

DataType MatrixInversePlugin::getOutputDataType(
    int32_t index, const nvinfer1::DataType* inputTypes, int32_t nbInputs) const noexcept
{
    assert(index == 0);
    return inputTypes[0];
}

// MatrixInversePluginCreator实现
PluginFieldCollection MatrixInversePluginCreator::mFC{};
std::vector<PluginField> MatrixInversePluginCreator::mPluginAttributes;

MatrixInversePluginCreator::MatrixInversePluginCreator()
{
    mPluginAttributes.clear();
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

const char* MatrixInversePluginCreator::getPluginName() const noexcept
{
    return MATRIX_INVERSE_PLUGIN_NAME;
}

const char* MatrixInversePluginCreator::getPluginVersion() const noexcept
{
    return MATRIX_INVERSE_PLUGIN_VERSION;
}

const PluginFieldCollection* MatrixInversePluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV2* MatrixInversePluginCreator::createPlugin(const char* name, const PluginFieldCollection* fc) noexcept
{
    MatrixInversePlugin* plugin = new MatrixInversePlugin();
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

IPluginV2* MatrixInversePluginCreator::deserializePlugin(
    const char* name, const void* serialData, size_t serialLength) noexcept
{
    MatrixInversePlugin* plugin = new MatrixInversePlugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

void MatrixInversePluginCreator::setPluginNamespace(const char* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace;
}

const char* MatrixInversePluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}
