#ifndef INDEX_PUT_PLUGIN_H
#define INDEX_PUT_PLUGIN_H

#include <NvInfer.h>
#include <vector>
#include <string>
#include <cuda_runtime.h>

namespace nvinfer1 {
namespace plugin {

// ============================================================
//   inputs[0]: x          [N, C]        kFLOAT  有效特征点
//   inputs[1]: geom_feats [N, 4]        kINT32  体素坐标(xi,yi,zi,bi)
//   inputs[2]: final      [B,C,Z,X,Y]   kFLOAT  零初始化体素
//
//   output[0]:            [B,C,Z,X,Y]   kFLOAT  填充后体素
// ============================================================

class IndexPutPlugin : public IPluginV2DynamicExt {
public:
    IndexPutPlugin();
    explicit IndexPutPlugin(const void* data, size_t length);
    ~IndexPutPlugin() override;

    // ── IPluginV2DynamicExt ──────────────────────────────────
    IPluginV2DynamicExt* clone() const noexcept override;

    DimsExprs getOutputDimensions(
        int32_t outputIndex,
        const DimsExprs* inputs,
        int32_t nbInputs,
        IExprBuilder& exprBuilder) noexcept override;

    bool supportsFormatCombination(
        int32_t pos,
        const PluginTensorDesc* inOut,
        int32_t nbInputs,
        int32_t nbOutputs) noexcept override;

    void configurePlugin(
        const DynamicPluginTensorDesc* in,
        int32_t nbInputs,
        const DynamicPluginTensorDesc* out,
        int32_t nbOutputs) noexcept override;

    size_t getWorkspaceSize(
        const PluginTensorDesc* inputs,
        int32_t nbInputs,
        const PluginTensorDesc* outputs,
        int32_t nbOutputs) const noexcept override;

    int32_t enqueue(
        const PluginTensorDesc* inputDesc,
        const PluginTensorDesc* outputDesc,
        const void* const* inputs,
        void* const* outputs,
        void* workspace,
        cudaStream_t stream) noexcept override;

    // ── IPluginV2 ────────────────────────────────────────────
    const char*  getPluginType()    const noexcept override;
    const char*  getPluginVersion() const noexcept override;
    int32_t      getNbOutputs()     const noexcept override;
    int32_t      initialize()              noexcept override;
    void         terminate()               noexcept override;
    size_t       getSerializationSize() const noexcept override;
    void         serialize(void* buffer)  const noexcept override;
    void         destroy()                noexcept override;
    void         setPluginNamespace(const char* ns) noexcept override;
    const char*  getPluginNamespace()   const noexcept override;

    // ── IPluginV2Ext ─────────────────────────────────────────
    DataType getOutputDataType(
        int32_t index,
        const nvinfer1::DataType* inputTypes,
        int32_t nbInputs) const noexcept override;

private:
    std::string mNamespace;

    // 运行时维度（来自 configurePlugin）
    // geom_feats: [mN, 4]
    // x:          [mN, mC]
    // final:      [mB, mC, mZ, mX, mY]
    int32_t mN{0};   // 有效点数（动态）
    int32_t mC{0};   // 通道数
    int32_t mB{0};   // batch size
    int32_t mZ{0};   // nx[2] ≈ 1
    int32_t mX{0};   // nx[0] ≈ 200
    int32_t mY{0};   // nx[1] ≈ 200

    DataType mDataType{DataType::kFLOAT};
};

// ============================================================
class IndexPutPluginCreator : public IPluginCreator {
public:
    IndexPutPluginCreator();
    ~IndexPutPluginCreator() override = default;

    const char* getPluginName()    const noexcept override;
    const char* getPluginVersion() const noexcept override;
    const PluginFieldCollection* getFieldNames() noexcept override;

    IPluginV2* createPlugin(
        const char* name,
        const PluginFieldCollection* fc) noexcept override;

    IPluginV2* deserializePlugin(
        const char* name,
        const void* serialData,
        size_t serialLength) noexcept override;

    void        setPluginNamespace(const char* ns) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    static PluginFieldCollection    mFC;
    static std::vector<PluginField> mPluginAttributes;
    std::string mNamespace;
};

} // namespace plugin
} // namespace nvinfer1

#endif // INDEX_PUT_PLUGIN_H
