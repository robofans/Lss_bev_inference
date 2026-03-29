#ifndef SORT_PLUGIN_H
#define SORT_PLUGIN_H

#include <NvInfer.h>
#include <vector>
#include <string>
#include <cuda_runtime.h>

namespace nvinfer1 {
namespace plugin {

// ============================================================
//   inputs[0]: ranks [N]        kINT32
//   output[0]: sort  [N]        kINT32
// ============================================================

class SortPlugin : public IPluginV2DynamicExt {
public:
    SortPlugin();
    explicit SortPlugin(const void* data, size_t length);
    ~SortPlugin() override;

    // IPluginV2
    const char* getPluginType()    const noexcept override { return "Sort"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    int  getNbOutputs()            const noexcept override { return 1; }
    int  initialize()              noexcept override { return 0; }
    void terminate()               noexcept override {}
    void destroy()                 noexcept override { delete this; }
    size_t getSerializationSize()  const noexcept override { return 0; }
    void serialize(void*)          const noexcept override {}
    void setPluginNamespace(const char* ns) noexcept override { mNs = ns; }
    const char* getPluginNamespace() const noexcept override { return mNs.c_str(); }
    IPluginV2DynamicExt* clone()   const noexcept override;

    // IPluginV2Ext
    DataType getOutputDataType(int, const DataType*, int) const noexcept override;

    // IPluginV2DynamicExt
    DimsExprs getOutputDimensions(int, const DimsExprs*, int,
                                  IExprBuilder&) noexcept override;
    bool supportsFormatCombination(int, const PluginTensorDesc*,
                                   int, int) noexcept override;
    void configurePlugin(const DynamicPluginTensorDesc*, int,
                         const DynamicPluginTensorDesc*, int) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int,
                            const PluginTensorDesc*, int) const noexcept override;
    int enqueue(const PluginTensorDesc*, const PluginTensorDesc*,
                const void* const*, void* const*,
                void*, cudaStream_t) noexcept override;


private:
    std::string mNs;
};

// ============================================================
class SortPluginCreator : public IPluginCreator {
public:
    SortPluginCreator();
    ~SortPluginCreator() override = default;

    const char* getPluginName()    const noexcept override { return "Sort"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &mFC; }

    IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override;

    IPluginV2* deserializePlugin(
        const char* name,
        const void* serialData,
        size_t serialLength) noexcept override;

    void setPluginNamespace(const char* ns) noexcept override { mNs = ns; }
    const char* getPluginNamespace() const noexcept override { return mNs.c_str(); }

private:
    std::string mNs;
    PluginFieldCollection mFC{0, nullptr};
};

} // namespace plugin
} // namespace nvinfer1

#endif // SORT_PLUGIN_H
