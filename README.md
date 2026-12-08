# Phân loại âm thanh môi trường đa nhãn

Demo Gradio chạy trên `127.0.0.1`, kết hợp **ensemble hai mô hình AudioSet 527 lớp**: [MIT Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) (`revision f826b80d28226b62986cc218e5cec390b1096902`, `safetensors`, BSD-3-Clause) và **PANNs CNN14 16 kHz** (`Cnn14_16k_mAP=0.438.pth`) theo tỷ lệ `0,65 × AST + 0,35 × CNN14`. Cả hai trả điểm độc lập cho 527 nhãn AudioSet.

## Chạy trên máy đã chuẩn bị

```powershell
cd E:\workspace\study\hoc_truong\deeplearning\multilabel_environmental_sound
.\.venv\Scripts\python.exe app.py
```

Mở `http://127.0.0.1:7860`, chọn WAV, MP3, FLAC, OGG hoặc ghi từ micrô rồi bấm **Phân tích âm thanh**. Với video, chọn tab **Video MP4**, tải tệp và bấm **Phân tích âm thanh trong video**. Ứng dụng phân tích đến hết tệp, với giới hạn tải lên 32 MB và đoạn âm thanh tối thiểu 0,25 giây.

MP4 cần có `ffmpeg.exe` trong PATH. Kiểm tra bằng `ffmpeg -version` trước khi chạy ứng dụng. Ứng dụng dùng track âm thanh đầu tiên, chuyển thẳng về PCM mono 16 kHz và bỏ qua hình ảnh. MP4 không có tiếng hoặc codec không giải mã được sẽ báo lỗi trên giao diện. Máy này đã có FFmpeg. Khi chuyển sang máy khác, dùng [bản FFmpeg cho Windows](https://ffmpeg.org/download.html#build-windows) và thêm thư mục `bin` vào PATH.

Thay **Số nhãn hiển thị tối đa** hoặc **Ngưỡng điểm dự đoán** để lọc kết quả hiện tại. Cả 527 nhãn AudioSet được hiển thị bằng tiếng Việt theo bảng `nhan_audioset_vi.tsv`. Bản dịch giữ nguyên mã nhãn và điểm của mô hình. Thanh hiển thị điểm sigmoid cho từng nhãn, nên tổng các điểm có thể lớn hơn 100%. Các nhãn AudioSet có thể chồng nghĩa.

Mẫu có sẵn `examples/dog-and-rain.wav` là bản trộn hai clip ESC-10 để minh họa tình huống nhiều âm thanh xuất hiện cùng lúc. Hai nguồn được cân biên độ trước khi trộn: [tiếng chó của Pierre Grandjean](https://freesound.org/people/Pierre%20Grandjean/sounds/203128/) và [tiếng mưa của laura222](https://freesound.org/people/laura222/sounds/181766/). Xem [ghi công của ESC-50](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE).

## Cài mới trên Windows x64

Yêu cầu Python 3.12 x64, driver NVIDIA tương thích CUDA 12.4 và ít nhất khoảng 8 GB ổ đĩa trống trên ổ chứa môi trường và thư mục tạm. Wheel PyTorch CUDA tải khoảng 2,5 GB, checkpoint khoảng 330 MiB. PyTorch wheel cung cấp runtime CUDA. Có thể kiểm tra driver bằng `nvidia-smi`.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --no-cache-dir 'torch==2.6.0+cu124' 'torchvision==0.21.0+cu124' 'torchaudio==2.6.0+cu124' --index-url https://download.pytorch.org/whl/cu124
& $python -m pip install --no-cache-dir -r requirements.txt
& $python -m pip check
& $python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
& $python app.py
```

Nguồn lệnh wheel dành cho Windows là [tài liệu PyTorch 2.6](https://pytorch.org/get-started/previous-versions/#v260). App tự chọn GPU và dùng FP16 khi CUDA khả dụng. Máy không có CUDA có thể thay riêng lệnh cài PyTorch bằng `& $python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu`. Dùng `& $python app.py --cpu` để kiểm tra nhánh CPU FP32.

Khi chưa có `model/`, lần chạy đầu tải trọng số vào `.cache/huggingface/`. Sau khi đã chạy thành công, có thể đặt `$env:HF_HUB_OFFLINE='1'` để xác nhận khả năng trình chiếu offline. Bản đã chuẩn bị trên máy này đọc `model/` trực tiếp.

## Luồng xử lý

1. Đọc lần lượt từng khối và chuyển về một kênh 16 kHz. MP4 dùng FFmpeg giải mã luồng âm thanh đầu tiên.
2. Quét **đa tỷ lệ cửa sổ**: luồng **Macro** (`4,0 giây`, bước `2,0 giây`) trên âm thanh gốc để bắt âm nền dài, và luồng **Micro** (`2,0 giây`, bước `1,0 giây`, căn sát đuôi `[-2,0s:]`) gộp cực đại giữa âm thanh gốc và bản lọc giảm nền tĩnh theo khối 30 giây để tách rõ sự kiện ngắn.
3. Trích xuất đặc trưng Kaldi log-Mel trực tiếp theo lô trên GPU/CPU và chạy song song **AST** (cắt token đệm thời gian thừa) cùng **PANNs CNN14** trong `torch.no_grad()` (CUDA FP16, tự chia lô nhỏ hơn nếu thiếu VRAM; CPU FP32 chạy từng cửa sổ), pha xác suất theo công thức `0,65 × AST + 0,35 × CNN14` rồi tổng hợp cực đại có trọng số giữa hai luồng.
4. Lọc **ngưỡng thích ứng 2 lớp**: nhãn nền (`Rain`, `Wind`, `Thunderstorm`, `Water`, `Speech`, `Music`, `Noise`...) áp ngưỡng `2,5 × base_threshold`; nhãn sự kiện ngắn áp `base_threshold` kèm **độ nổi bật cục bộ** (`prob > median + 0,04`, miễn trừ cho tín hiệu kéo dài có `median ≥ 1,5 × base_threshold`). Dòng thời gian dùng ngưỡng duy trì (`0,5×`), gộp các cửa sổ giao nhau và hiển thị trực quan bằng **biểu đồ Gantt** kèm bảng phân trang 24 khoảng. Mặc định hiển thị 8 nhãn tổng hợp và dùng ngưỡng **0,080** từ `evaluation-settings.json`.
5. **Hậu xử lý gộp nhãn theo ngữ nghĩa (`label_consolidation.py`):** Ẩn nhãn cha trừu tượng (`Động vật`, `Phương tiện`, `Âm thanh chất lỏng`, `Im lặng`...) khi có nhãn con cụ thể, và gom 30 cụm đồng nghĩa tiếng Việt (ví dụ rút 8 dòng lặp của `simple_01_dog.wav` thành 1 dòng `Tiếng chó sủa` duy nhất). Có thể bật/tắt tức thì bằng checkbox trên giao diện mà không ảnh hưởng điểm chấm `evaluate.py`.
6. **Giám sát Video & cảnh báo té ngã đa phương thức (`fall_monitor.py`):** Tab `🚨 Giám sát Video (Té ngã - Audio + YOLO)` áp dụng cơ chế **Audio-Triggered Vision** — chỉ gọi `YOLOv8n-pose` (lazy-load vào `model/yolov8n-pose.pt`) tại các mốc trước/sau âm thanh va đập/la hét (kèm luồng dự phòng quét `0,8s/khung` cho té ngã im lặng), đối chiếu chéo 4 mức (`danger`, `warning`, `info`, `safe`) và tự động đẩy cảnh báo kèm ảnh khung xương về điện thoại qua `ntfy.sh` (`urllib.request`, `timeout=5s`).
7. Matplotlib vẽ dạng sóng toàn tệp với các biên độ đỉnh đã thu gọn và phổ Mel của tối đa 30 giây đầu. Biểu đồ được đóng sau khi xuất ảnh.

**Suy luận mô hình** là thời gian forward, có đồng bộ CUDA. **Giải mã + đặc trưng + suy luận** bao gồm đọc âm thanh, tiền xử lý và trả điểm, chưa gồm vẽ biểu đồ hay thời gian truyền qua trình duyệt. Lần đầu vẽ biểu đồ có thể lâu hơn.

Demo này dùng checkpoint có sẵn để suy luận. Mã tự huấn luyện và so sánh kiến trúc nằm ở dự án `environmental_sound_classifier`. Hai mô hình ESC-10 và demo AST giải hai bài toán khác nhau, nên cần trình bày riêng kết quả đánh giá.

## Kiểm tra và số liệu tại máy demo

### Đánh giá 20 tệp và 68 khoảng đã gán nhãn

Số đo từ [báo cáo đánh giá thực tế](EVALUATION_REPORT.md), chỉ tính 15 nhóm được gán nhãn trong bộ thử. Ngưỡng được chọn trên 12 tệp (ưu tiên Precision > 85% rồi cực đại hóa micro-F1), sau đó kiểm tra trên 8 tệp còn lại. Các bản trộn tái sử dụng nguồn âm thanh, nên phép thử này đánh giá hành vi trên bộ demo.

| Cấu hình & Phạm vi | Ngưỡng | Precision | Recall | F1 | Phát hiện theo thời gian | Xử lý TB/tệp | VRAM tensor đỉnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| AST 4/2 (trước) · 20 tệp | 0,150 | 96,4% | 37,0% | 53,5% | 18/68 | — | — |
| AST 4/2 (trước) · 20 tệp | 0,025 | 77,8% | 67,1% | 72,1% | 35/68 (51,5%) | 390,6 ms | 289,2 MiB |
| **AST + CNN14 đa tỷ lệ (mới) · 20 tệp** | **0,080** | **96,0%** | **65,8%** | **78,0%** | **38/68 (55,9%)** | **279,3 ms** | **435,2 MiB** |
| AST 4/2 (trước) · 8 tệp đối chiếu | 0,025 | 80,0% | 69,0% | 74,1% | 14/27 (51,9%) | — | — |
| **AST + CNN14 đa tỷ lệ (mới) · 8 tệp đối chiếu** | **0,080** | **95,7%** | **75,9%** | **84,6%** | **17/27 (63,0%)** | — | — |

Trên RTX 4050 FP16, 496 cửa sổ (Macro 4/2s + Micro 2/1s) đạt trung bình **279,3 ms xử lý trọn luồng/tệp** (nhanh hơn cả bản AST đơn cũ `390,6 ms/tệp` nhờ Kaldi fbank theo lô trên GPU và khởi tạo nhân CUDA lúc nạp mô hình). VRAM tensor đỉnh **435,2 MiB** (524,0 MiB reserved / 6.144 MiB). Số đo không gồm vẽ biểu đồ và truyền qua trình duyệt.

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe app.py
```

Nếu demo đang chạy, hãy dừng nó trước khi đánh giá để chỉ có một tiến trình nạp mô hình. Sau đó vào **Tệp âm thanh / Micrô → Mẫu thử nhanh**:

1. **Đơn nhãn · Chó sủa** để giới thiệu thanh điểm và phổ Mel.
2. **Kịch bản A · Mưa và gió** hoặc **Kịch bản B · Chồng nhiều âm** để so sánh nhãn nền với sự kiện xen kẽ.
3. **Kịch bản C · Tiếng chim cuối tệp (`complex_15.wav`)** để chỉ khoảng phát hiện **gõ bàn phím (00:00–00:22)**, **mèo kêu (00:00–00:06; đáp án 00:01,5–00:03,0)** và **chim hót (00:20–00:25; đáp án 00:22,5–00:25,0)** với cửa sổ đuôi đạt **54,2%–56,7%** cho nhóm chim (không có báo nhầm trong 15 nhóm). Riêng nguồn `footsteps` từ ESC-50 trong tệp này có đặc trưng tiếng gõ gỗ ngắn nên cả AST và CNN14 chấm nhãn `Knock`/`Tap` (41%–59%) thay vì `Walk, footsteps` (≤ 1,9%). Có thể thay đổi ngưỡng trực tiếp để minh họa đánh đổi giữa phát hiện và báo nhầm.

[Đáp án và toàn bộ 20 tệp](test_samples/GROUND_TRUTH.md) · [Kiểm tra bốn nút chạy một lần bấm trên Edge](verification-final-demo.json).

### Kiểm tra các luồng trước đây

[Kiểm tra cửa sổ trượt](verification-timeline.json) với WAV và MP4 dài 38 giây. Tệp thử ghép nền mưa với hai đoạn chó sủa dài 1,5 giây, bắt đầu khoảng giây 22 và 34. Cả hai định dạng được phân tích đủ 18 cửa sổ trên RTX 4050 FP16. Ở ngưỡng 0,15, nhãn **Tiếng sủa gâu gâu** xuất hiện ở các khoảng 00:20–00:26 và 00:32–00:38. Đây là phép thử chức năng trên một tệp ghép, chưa phải điểm đánh giá độ chính xác trên bộ dữ liệu.

```powershell
.\.venv\Scripts\python.exe verify_demo.py examples\dog-and-rain.wav --output verification-local.json
```

Các số đo dưới đây thuộc **bản phân tích clip trước khi thêm cửa sổ trượt**, không dùng để ước tính thời gian toàn tệp:

- [CUDA FP16](verification.json): 12 lượt đã nạp model, p50 forward 32,31 ms và p95 55,55 ms. Peak bộ nhớ tensor CUDA của PyTorch là 203,7 MiB, chưa gồm CUDA driver và phần đặt trước của allocator. Peak working set của tiến trình kiểm tra là 1.027,2 MiB.
- [CPU FP32](verification-cpu.json): đã tắt hiển thị CUDA cho tiến trình để test cơ chế tự chuyển sang CPU. Trung vị forward khoảng 3,80 giây trên hai lượt đã nạp model. Đây là clip khác với phép đo CUDA nên dùng làm số tham khảo.
- [Gradio](verification-web.json): tải WAV qua HTTP, nhận hai ảnh phổ và kiểm tra giới hạn Top K với hai ngưỡng. Ở ngưỡng 0,05 và Top 10, mẫu trả đồng thời các nhãn mưa và chó.
- [Luồng ghi âm trên Edge](verification-microphone.json): đã nhấn ghi, dừng, gửi bản ghi và nhận kết quả CUDA. Kiểm thử dùng micro giả lập phát mẫu WAV. Trước buổi bảo vệ, cấp quyền và thử micro vật lý của laptop một lần.
- Cả hai lượt kiểm tra đều giải mã được WAV, MP3, FLAC và OGG, từ chối tệp rỗng, clip quá ngắn hoặc tệp hỏng và tạo đủ hai biểu đồ. Trong mẫu trộn, tiếng mưa nổi rõ và nhãn chó sủa có điểm thấp hơn ngưỡng 0,20. Thử giảm ngưỡng để minh họa đánh đổi giữa bỏ sót và nhận nhầm.
