无人机巡查、农田监测 深度学习yolov8训练无人机罂粟检测数据集   如何构建  yolo8+streamlit 基于YOLOv8的罂粟毒品植株识别系统
@[toc]
以下文字及代码仅供参考学习使用。

基于深度学习YOLOv8的罂粟毒品植株识别系统


数据集的一些情况。

罂粟数据集。标注为yolo目标检测数据集，txt标签，可用再yolo5 yolo7 yolo8 yolo9 yolo10等目标检测模型。数据集已划分好训练集（1088张图片）验证集（201张图片），图片均为无人机俯拍视角，均为现实场景下实拍原图，不含任何数据增强的图片。yolo8实测map为83.9%。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/39816e24540747ffbb844ffe238d25ee.png)


基于YOLOv8的罂粟毒品植株识别系统![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4da33360e18d482896ece524772b3af2.png)


技术栈:yolo8+streamlit
项目应用：可以将模型部署到实际应用中，如无人机巡查、农田监测等场景。实时监测并识别罂粟植株，防止非法种植。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3db2207842ab4fde9028bc611b0688d2.png)


项目预实现目标功能

1.可以识别图片与视频，也支持本地摄像头识别。其中图片识别支持统计检测到的物体数量，并以表格形式返回到前端页面显示，表格支持搜索、查询、excel导出
2.可以通过UI界面动态调节模型置信度与IOU，系统可以根据电脑配置的运行环境自动选择模型进行加速推理，若运行环境为GPU,选择pt模型推理，若为CPU运行环境，选择onnx模型加速推理

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a0b29ef7c53f4ad4ac7f61a16156ec3a.png)
基于YOLOv8构建一个罂粟毒品植株识别系统，并将其部署到实际应用中，我们可按照以下步骤进行：

# YOLOv8 罂粟植株检测系统部署代码示例仅供参考学习使用。

## 一、环境搭建

### 1. 安装CUDA驱动
首先确认你的GPU型号，然后从NVIDIA官网下载并安装对应的CUDA驱动。

验证安装：
```bash
nvidia-smi
```

### 2. 安装Anaconda
从官网下载Anaconda安装包并安装：
```bash
bash Anaconda3-2023.07-Linux-x86_64.sh
```

### 3. 创建Python虚拟环境
```bash
conda create -n yolo_env python=3.9
conda activate yolo_env
```

## 二、项目依赖安装

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib streamlit pandas openpyxl
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9c4013417a704bceb59fceea3e3d7ee3.png)

## 三、数据集准备

假设同学你的数据集结构如下：
```
poppy_dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

## 四、创建data.yaml文件

在项目根目录下创建`data.yaml`文件：
```yaml
train: ./poppy_dataset/images/train
val: ./poppy_dataset/images/val

nc: 1  # 类别数量
names: ['poppy']  # 类别名称
```

## 五、模型训练

### 1. 下载YOLOv8预训练模型
```bash
curl -O https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

### 2. 开始训练
创建`train.py`文件：

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')

# 开始训练
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='poppy_detection',
    project='poppy_project'
)
```

运行训练：
```bash
python train.py
```

## 六、模型验证

```python
# 验证最佳模型
metrics = model.val()
print(f"mAP: {metrics.box.map:.4f}")
print(f"mAP50: {metrics.box.map50:.4f}")
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7760116f87fb4173891859a06b591377.png)

## 七、模型导出

```python
# 导出ONNX格式
model.export(format='onnx')
```

这将在`runs/detect/poppy_detection/weights`目录下生成`best.onnx`文件。

## 八、Streamlit应用开发

创建`app.py`文件：

```python
import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd

@st.cache_resource
def load_model():
    # 根据设备自动选择模型
    if 'cuda' in st.session_state.get('device', '') and torch.cuda.is_available():
        return YOLO('poppy_project/poppy_detection/weights/best.pt')
    else:
        return YOLO('poppy_project/poppy_detection/weights/best.onnx', device='cpu')

model = load_model()

def detect_objects(image, conf_threshold, iou_threshold):
    results = model(image, conf=conf_threshold, iou=iou_threshold)
    return results[0].boxes.xyxy.cpu().numpy(), results[0].boxes.conf.cpu().numpy()

def main():
    st.set_page_config(page_title="罂粟植株识别系统", layout="wide")
    st.title("基于YOLOv8的罂粟毒品植株识别系统")

    # 设备检测
    if 'device' not in st.session_state:
        st.session_state.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    device_col, _ = st.columns([1, 3])
    with device_col:
        st.selectbox("运行设备", options=['auto', 'cpu', 'cuda'], index=0, key='device_select')
    
    conf_threshold = st.slider("置信度阈值", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    iou_threshold = st.slider("IOU阈值", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

    detection_type = st.radio("检测模式", ("图片检测", "视频检测", "实时摄像头"))

    if detection_type == "图片检测":
        uploaded_file = st.file_uploader("上传图片", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)
            
            boxes, confs = detect_objects(image, conf_threshold, iou_threshold)
            
            detected_count = 0
            for box, conf in zip(boxes, confs):
                if conf > conf_threshold:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(image, f"Poppy {conf:.2f}", (x1, y1 - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    detected_count += 1
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, channels="BGR", use_column_width=True)
            with col2:
                st.subheader("检测结果")
                st.write(f"检测到罂粟植株数量: {detected_count}")
                
                # 显示详细检测信息
                df = pd.DataFrame({
                    '对象': [f'罂粟 #{i+1}' for i in range(detected_count)],
                    '置信度': [f'{c:.2%}' for c in confs[:detected_count]]
                })
                
                st.dataframe(df)
                
                # 导出功能
                if detected_count > 0:
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "导出为CSV",
                        data=csv,
                        file_name="detection_results.csv",
                        mime="text/csv"
                    )

    elif detection_type == "视频检测":
        uploaded_video = st.file_uploader("上传视频", type=["mp4"])
        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False) 
            tfile.write(uploaded_video.read())
            
            cap = cv2.VideoCapture(tfile.name)
            stframe = st.empty()
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 调整帧大小以加快处理速度
                frame = cv2.resize(frame, (640, 480))
                
                boxes, confs = detect_objects(frame, conf_threshold, iou_threshold)
                
                for box, conf in zip(boxes, confs):
                    if conf > conf_threshold:
                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"Poppy {conf:.2f}", (x1, y1 - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                stframe.image(frame, channels="BGR")
            
            cap.release()

    elif detection_type == "实时摄像头":
        run = st.checkbox('启动摄像头')
        FRAME_WINDOW = st.image([])
        
        cap = cv2.VideoCapture(0)
        
        while run:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # 调整帧大小以加快处理速度
            frame = cv2.resize(frame, (640, 480))
            
            boxes, confs = detect_objects(frame, conf_threshold, iou_threshold)
            
            for box, conf in zip(boxes, confs):
                if conf > conf_threshold:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"Poppy {conf:.2f}", (x1, y1 - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            FRAME_WINDOW.image(frame, channels="BGR")
        
        cap.release()

if __name__ == "__main__":
    main()
```

## 九、运行应用

```bash
streamlit run app.py
```

## 十、系统优化建议（选择观看）

1. **性能优化**:
   - 使用TensorRT进行模型加速
   - 对输入图像进行适当缩放（保持比例的前提下调整到合适尺寸）
   - 使用FP16精度推理

2. **准确率提升**:
   - 可尝试使用更大的YOLOv8模型（如yolov8m.pt或yolov8l.pt）
   - 增加训练轮数并调整学习率调度
   - 在训练时添加更多数据增强策略

3. **部署优化**:
   - 使用Docker容器化部署
   - 使用Flask/Gunicorn/Nginx构建生产级API服务
   - 在边缘设备上部署时可考虑使用ONNX Runtime


### 1. 环境准备

首先，确保你的开发环境已经安装了必要的库和工具。这里主要需要的是`ultralytics`（YOLOv8的官方库）和`streamlit`。

```bash
pip install ultralytics streamlit
```

### 2. 数据集准备

数据集已划分好了训练集和验证集。假设同学数据集目录结构如下：

```
dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

### 3. 训练模型

使用YOLOv8进行模型训练非常简单，只需要几行代码即可完成。

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')

# 开始训练
results = model.train(data='path/to/your/data.yaml', epochs=50, imgsz=640)
```

其中，`data.yaml`文件定义了数据集的相关信息，例如：

```yaml
train: path/to/your/dataset/images/train
val: path/to/your/dataset/images/val

nc: 1  # 类别数量
names: ['poppy']  # 类别名称
```

### 4. 部署模型

接下来，使用Streamlit创建一个简单的Web界面来展示模型的检测结果。

#### 4.1 创建Streamlit应用

在项目根目录下创建一个名为`app.py`的文件，并编写以下代码：

```python
import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd

# 加载训练好的模型
model = YOLO('path/to/your/best.pt')

def detect_objects(image):
    results = model(image)
    return results[0].boxes.xyxy.cpu().numpy(), results[0].boxes.conf.cpu().numpy()

def main():
    st.title("基于YOLOv8的罂粟毒品植株识别系统")

    confidence_threshold = st.slider("调整置信度", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    iou_threshold = st.slider("调整IOU", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

    detection_type = st.radio("检测类型", ("图片检测", "视频检测", "本地摄像头检测"))

    if detection_type == "图片检测":
        uploaded_file = st.file_uploader("上传图片", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image = cv2.imdecode(np.frombuffer(uploaded_file.read(), np.uint8), 1)
            boxes, confs = detect_objects(image)
            for box, conf in zip(boxes, confs):
                if conf > confidence_threshold:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(image, f"poppy {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            st.image(image, channels="BGR")

    elif detection_type == "视频检测":
        uploaded_video = st.file_uploader("上传视频", type=["mp4"])
        if uploaded_video is not None:
            video_bytes = uploaded_video.read()
            with open("temp.mp4", "wb") as f:
                f.write(video_bytes)
            cap = cv2.VideoCapture("temp.mp4")
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                boxes, confs = detect_objects(frame)
                for box, conf in zip(boxes, confs):
                    if conf > confidence_threshold:
                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"poppy {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                st.image(frame, channels="BGR")
            cap.release()

    elif detection_type == "本地摄像头检测":
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            boxes, confs = detect_objects(frame)
            for box, conf in zip(boxes, confs):
                if conf > confidence_threshold:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"poppy {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            st.image(frame, channels="BGR")
        cap.release()

if __name__ == "__main__":
    main()
```

#### 4.2 运行Streamlit应用

在终端中运行以下命令启动Streamlit应用：

```bash
streamlit run app.py
```


