# 项目说明

本项目基于 PyTorch 实现了 Lift-Splat-Shoot (ECCV 2020) 的部署与加速，支持 ONNX 导出与 TensorRT 推理，并集成了自定义插件。相关脚本与插件已全部开源，测试数据采用 nuScenes mini 数据集。

# 导出与验证流程

1. 使用 `tool/export_onnx.py` 导出 ONNX 模型。
2. 编译 `plugin/cpp` 目录下的自定义 TensorRT 插件。
3. 导出 TensorRT 引擎：
   ```bash
   trtexec --onnx=model/model.onnx --plugins=plugin/cpp/build/lib/liblss_trt_plugins.so --saveEngine=model/model.trt --verbose 2>&1
   ```
4. 一致性验证：可使用 `tool/verify_consistency.py` 测试 TensorRT 与 PyTorch 推理结果的一致性。

# 推理与测试

## 单帧推理性能

- PyTorch 推理：
  - 在 3050Ti 笔记本 GPU 上，正式推理 50 次，平均每帧耗时约 40.05 ms。
  - 运行命令：
    ```bash
    python tool/infrance_pytorch.py
    ```

- TensorRT FP32 推理：
  - 在 3050Ti 笔记本 GPU 上，正式推理 50 次，平均每帧耗时约 21.80 ms。
  - 运行命令：
    ```bash
    python tool/infrance_trt.py
    ```

## 批量可视化

- 批量可视化 PyTorch 推理结果：
  ```bash
  python main.py viz_model_preds mini/trainval --modelf=MODEL_LOCATION --dataroot=NUSCENES_ROOT --map_folder=NUSCENES_MAP_ROOT
  # 示例：
  python main.py viz_model_preds mini --modelf=./model/model525000.pt --dataroot=./data/nuscenes --map_folder=./data/nuscenes/mini
  ```

- 批量可视化 TensorRT 推理结果：
  ```bash
  python tool/infrance_show_by_trt.py
  ```

# 备注

- 推荐优先使用 mini 数据集进行测试。
- 若需自定义插件或模型结构，请确保重新导出 ONNX 和 TensorRT 引擎。
- 更多细节请参考各脚本内注释。
