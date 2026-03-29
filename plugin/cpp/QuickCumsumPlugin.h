#ifndef QUICK_CUMSUM_PLUGIN_H
#define QUICK_CUMSUM_PLUGIN_H

#include <NvInfer.h>
#include <vector>
#include <string>
#include <cuda_runtime.h>

namespace nvinfer1 {
namespace plugin {

// ============================================================
// QuickCumsum TensorRT Plugin
//
// PyTorch 等价逻辑 (src/tools.py → QuickCumsum.forward):
//   1. x = x.cumsum(0)
//   2. kept[:-1] = (ranks[1:] != ranks[:-1]);  kept[-1] = True
//   3. x, geom_feats = x[kept], geom_feats[kept]
//   4. x = cat(x[:1], x[1:] - x[:-1])
//
// 输入:
//   inputs[0]: x          [N, C]   kFLOAT
//   inputs[1]: geom_feats [N, 4]   kINT32
//   inputs[2]: ranks      [N]      kINT32
//
// 输出（声明为 [N, ...]，实际有效行数 M ≤ N）:
//   output[0]: x_out      [N, C]   kFLOAT   前 M 行有效，后 N-M 行为 0
//   output[1]: geom_out   [N, 4]   kINT32   前 M 行有效，后 N-M 行为 -1
// ============================================================

class QuickCumsumPlugin : public IPluginV2DynamicExt {
public:
    QuickCumsumPlugin();
    explicit QuickCumsumPlugin(const void* data, size_t length);
    ~QuickCumsumPlugin() override;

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
    const char*  getPluginType()       const noexcept override;
    const char*  getPluginVersion()    const noexcept override;
    int32_t      getNbOutputs()        const noexcept override;
    int32_t      initialize()                noexcept override;
    void         terminate()                 noexcept override;
    size_t       getSerializationSize() const noexcept override;
    void         serialize(void* buffer) const noexcept override;
    void         destroy()                   noexcept override;
    void         setPluginNamespace(const char* ns) noexcept override;
    const char*  getPluginNamespace()  const noexcept override;

    // ── IPluginV2Ext ─────────────────────────────────────────
    DataType getOutputDataType(
        int32_t index,
        const nvinfer1::DataType* inputTypes,
        int32_t nbInputs) const noexcept override;

private:
    std::string mNamespace;

    // 运行时维度
    int32_t  mN{0};        // 输入点数
    int32_t  mC{0};        // 通道数
    int32_t  mOutN{0};     // 实际输出点数 M（enqueue 后更新）

    DataType mDataType{DataType::kFLOAT};
};

// ============================================================
// Creator
// ============================================================
class QuickCumsumPluginCreator : public IPluginCreator {
public:
    QuickCumsumPluginCreator();
    ~QuickCumsumPluginCreator() override = default;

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

#endif // QUICK_CUMSUM_PLUGIN_H
