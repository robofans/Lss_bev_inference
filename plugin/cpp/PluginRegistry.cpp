// TensorRT 插件注册
#include "MatrixInversePlugin.h"
#include "IndexPutPlugin.h"
#include "SortPlugin.h"
#include "QuickCumsumPlugin.h"
#include <NvInfer.h>

using namespace nvinfer1;
using namespace plugin;

// 创建插件创建器的全局实例
namespace {
    MatrixInversePluginCreator gMatrixInversePluginCreator;
    IndexPutPluginCreator gIndexPutPluginCreator;
    SortPluginCreator gSortPluginCreator;
    QuickCumsumPluginCreator gQuickCumsumPluginCreator;

    // 在库加载时自动注册插件
    class PluginRegistrar {
    public:
        PluginRegistrar() {
            // 注册 MatrixInverse 插件
            getPluginRegistry()->registerCreator(gMatrixInversePluginCreator, "");
            
            // 注册 IndexPut 插件
            getPluginRegistry()->registerCreator(gIndexPutPluginCreator, "");

            // 注册 sort 插件
            getPluginRegistry()->registerCreator(gSortPluginCreator, ""); 

            // 注册 QuickCumsum 插件
            getPluginRegistry()->registerCreator(gQuickCumsumPluginCreator, "");
        }
    };
    
    // 静态初始化
    static PluginRegistrar gPluginRegistrar;
}

// TensorRT 插件初始化函数（供动态加载使用）
extern "C" {

bool initLibNvInferPlugins(void* logger, const char* libNamespace) {
    return true;
}

} // extern "C"