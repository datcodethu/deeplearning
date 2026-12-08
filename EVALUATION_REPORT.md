# Đối chiếu AST và AST + CNN14 trên 20 tệp

Cùng đáp án, 15 nhóm AudioSet và phép tính micro-average. Chọn ngưỡng trên 12 tệp, 8 tệp còn lại chỉ để đối chiếu. Ứng viên ưu tiên ngưỡng có precision >85% trên tập chọn nếu có, rồi chọn F1 cao nhất. Đây là bộ kiểm thử nội bộ với nguồn thu tái sử dụng.

| Cấu hình | Ngưỡng | Precision | Recall | F1 | Khoảng đúng | Forward ms/tệp | Xử lý ms/tệp | VRAM tensor đỉnh | RAM đỉnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AST 4/2 (trước) | 0.025 | 77.8% | 67.1% | 72.1% | 35/68 | 254.5 | 390.6 | 289.2 MiB | 1077.0 MiB |
| AST + CNN14, 4/2 và 2/1 (thử) | 0.080 | 96.0% | 65.8% | 78.0% | 38/68 | 421.4 | 585.5 | 435.2 MiB | 1495.8 MiB |

Thời gian xử lý gồm đọc, đặc trưng và suy luận, chưa gồm vẽ biểu đồ. Forward gồm lượt đầu; cả hai đo trên RTX 4050 FP16.

**Quyết định:** Đặt ensemble làm mặc định.

Cổng triển khai yêu cầu Precision >85%, F1 >78%, cả hai tăng tối thiểu 0,5 điểm % so với bản trước, và thời gian xử lý trung bình <600 ms/tệp.

## Kiểm tra riêng complex_15.wav và tập đối chiếu

| Cấu hình | F1 trên 8 tệp | Mèo kêu | Bước chân | Chim hót |
|---|---:|---|---|---|
| AST 4/2 (trước) | 74.1% | Hụt | Hụt | Có |
| AST + CNN14, 4/2 và 2/1 (thử) | 84.6% | Có | Hụt | Có |

## Chi tiết ứng viên · Đánh giá định lượng mô hình nhận diện âm thanh

## Cách tính

- Phân loại **15 nhóm đã gán nhãn**. Mỗi nhóm lấy max của các ID AudioSet trong bảng ánh xạ, rồi lấy max theo thời gian và áp ngưỡng. Không giới hạn 8 nhãn để không trộn hiệu quả đầu ra với lựa chọn hiển thị. Nhãn ngoài 15 nhóm không tính vào Precision/Recall/F1 vì nguồn chưa được gán nhãn đầy đủ cho 527 lớp. Mỗi ô điểm là micro-average trên cặp tệp/nhóm.
- Một khoảng chèn được tính phát hiện nếu có một khoảng dự đoán cùng nhóm phủ ít nhất 50% đáp án và có IoU thời gian ≥ 0,15. Khoảng dự đoán gộp các cửa sổ liền nhau vượt ngưỡng.
- Quét ngưỡng theo F1 trên 12 tệp (3 tệp đầu mỗi nhóm theo tên). 8 tệp còn lại dùng để đối chiếu ngưỡng; toàn bộ 20 tệp được báo cáo. Các bản trộn tái sử dụng nguồn, nên đây không phải đánh giá độc lập về nguồn thu hay bằng chứng khả năng khái quát ngoài phòng thử nghiệm.

Ứng viên hai tỷ lệ: macro 4/2 giây (âm thanh gốc) và micro 2/1 giây (gộp cực đại âm thanh gốc và lọc nổi bật sự kiện bằng giảm nền phổ theo khối 30 giây). CNN14 pha với AST theo tỷ lệ 35/65. Macro ưu tiên nhãn nền; micro ưu tiên nhãn ngắn. Nhãn nền dùng 2,5 lần ngưỡng; nhãn sự kiện phải vượt trung vị của chính nhãn đó thêm 0,04 (trừ tín hiệu kéo dài có trung vị ≥ 1,5 lần ngưỡng), và dòng thời gian dùng ngưỡng duy trì 0,5 lần. Ngưỡng thử: **0.080**.

## Precision, Recall, F1 và tỷ lệ phát hiện sự kiện

| Phạm vi | Ngưỡng | TP/FP/FN | Precision | Recall | F1 | Khoảng phát hiện |
|---|---:|---:|---:|---:|---:|---:|
| Toàn bộ | 0.080 | 48/2/25 | 96.0% | 65.8% | 78.0% | 38/68 (55.9%) |
| Simple | 0.080 | 5/0/0 | 100.0% | 100.0% | 100.0% | — |
| A | 0.080 | 17/1/8 | 94.4% | 68.0% | 79.1% | 13/25 (52.0%) |
| B | 0.080 | 13/0/10 | 100.0% | 56.5% | 72.2% | 12/23 (52.2%) |
| C | 0.080 | 13/1/7 | 92.9% | 65.0% | 76.5% | 13/20 (65.0%) |
| tune | 0.080 | 26/1/18 | 96.3% | 59.1% | 73.2% | 21/41 (51.2%) |
| holdout | 0.080 | 22/1/7 | 95.7% | 75.9% | 84.6% | 17/27 (63.0%) |

## Quét ngưỡng (12 tệp dùng để chọn)

| Ngưỡng | F1 | Khoảng phát hiện |
|---:|---:|---:|
| 0.025 | 64.2% | 23/41 |
| 0.030 | 65.0% | 23/41 |
| 0.035 | 65.0% | 23/41 |
| 0.040 | 65.8% | 23/41 |
| 0.045 | 67.5% | 23/41 |
| 0.050 | 68.4% | 21/41 |
| 0.055 | 69.3% | 21/41 |
| 0.060 | 70.3% | 21/41 |
| 0.065 | 70.3% | 21/41 |
| 0.070 | 71.2% | 21/41 |
| 0.075 | 71.2% | 21/41 |
| 0.080 | 73.2% | 21/41 |
| 0.085 | 71.4% | 19/41 |
| 0.090 | 71.4% | 19/41 |
| 0.095 | 71.4% | 19/41 |
| 0.100 | 71.4% | 19/41 |
| 0.105 | 71.4% | 19/41 |
| 0.110 | 71.4% | 19/41 |
| 0.115 | 69.6% | 18/41 |
| 0.120 | 69.6% | 18/41 |

## Đối chiếu từng tệp

| Tệp | Nhóm | Đúng | Thừa trong 15 nhóm | Thiếu | Khoảng phát hiện | Cửa sổ | Forward ms |
|---|---|---|---|---|---:|---:|---:|
| simple_01_dog.wav | Simple | dog | — | — | — | 6 | 664.8 |
| simple_02_siren.wav | Simple | siren | — | — | — | 6 | 147.7 |
| simple_03_rain.wav | Simple | rain | — | — | — | 6 | 116.3 |
| simple_04_glass_breaking.wav | Simple | glass_breaking | — | — | — | 6 | 100.7 |
| simple_05_keyboard.wav | Simple | keyboard_typing | — | — | — | 6 | 85.8 |
| complex_01.wav | A | car_horn; dog; rain | — | footsteps; wind | 3/5 | 31 | 780.8 |
| complex_02.wav | A | glass_breaking; pouring_water; siren | — | clapping; keyboard_typing | 2/5 | 34 | 646.0 |
| complex_03.wav | A | cat; chirping_birds; crying_baby; rain; thunderstorm | dog | — | 5/5 | 30 | 509.7 |
| complex_04.wav | A | dog; pouring_water | — | clock_alarm; footsteps; wind | 1/5 | 33 | 514.6 |
| complex_05.wav | A | glass_breaking; keyboard_typing; siren; thunderstorm | — | clapping | 2/5 | 36 | 593.2 |
| complex_06.wav | B | dog; rain; siren | — | car_horn; wind | 3/5 | 28 | 695.9 |
| complex_07.wav | B | crying_baby | — | cat; glass_breaking; wind | 1/4 | 28 | 351.5 |
| complex_08.wav | B | pouring_water | — | clapping; clock_alarm; footsteps; keyboard_typing | 0/5 | 28 | 347.3 |
| complex_09.wav | B | car_horn; chirping_birds; glass_breaking; thunderstorm | — | — | 4/4 | 28 | 361.6 |
| complex_10.wav | B | crying_baby; dog; rain; siren | — | keyboard_typing | 4/5 | 28 | 373.2 |
| complex_11.wav | C | dog; glass_breaking; rain | — | cat | 3/4 | 27 | 503.9 |
| complex_12.wav | C | car_horn; chirping_birds; thunderstorm | — | clapping | 3/4 | 31 | 384.7 |
| complex_13.wav | C | crying_baby | — | clock_alarm; footsteps; pouring_water | 1/4 | 34 | 418.4 |
| complex_14.wav | C | dog; glass_breaking; siren | car_horn | wind | 3/4 | 34 | 414.4 |
| complex_15.wav | C | cat; chirping_birds; keyboard_typing | — | footsteps | 3/4 | 36 | 418.5 |

## Sự kiện sát cuối complex_15.wav

Chim hót được chèn tại **00:22,5–00:25,0**.

| Bắt đầu (s) | Kết thúc (s) | Điểm nhóm chim |
|---:|---:|---:|
| 20.00 | 24.00 | 39.9% |
| 21.00 | 23.00 | 38.3% |
| 22.00 | 24.00 | 56.7% |
| 22.00 | 25.00 | 41.2% |
| 23.00 | 25.00 | 54.2% |

Ở ngưỡng 0.080: **phát hiện**. Khoảng dự đoán nhóm chim: 20.00–25.00s.

## Hiệu năng Windows

| Thiết bị | Số cửa sổ | Forward TB ms/tệp | Forward TB ms/cửa sổ | Xử lý TB ms/tệp | VRAM tensor đỉnh | VRAM dành riêng đỉnh | RAM tiến trình đỉnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA · NVIDIA GeForce RTX 4050 Laptop GPU · FP16 · AST + CNN14 | 496 | 421.4 | 17.0 | 585.5 | 435.2 MiB | 524.0 MiB | 1495.8 MiB |

PyTorch 2.6.0+cu124; trọng số torch.float16. Forward đồng bộ CUDA, gồm cả lần đầu, chưa gồm vẽ biểu đồ hoặc truyền qua giao diện. VRAM là thống kê bộ cấp phát PyTorch; RAM là peak working set của tiến trình, không phải tổng RAM máy.

## Mã nhãn AudioSet được chấm

- `dog`: 74, 75, 76, 77, 78, 79, 80.
- `cat`: 81, 82, 83, 84, 85.
- `chirping_birds`: 111, 112, 113.
- `rain`: 289, 290, 291.
- `thunderstorm`: 286, 287.
- `pouring_water`: 445, 449.
- `wind`: 283, 285.
- `keyboard_typing`: 384, 386.
- `siren`: 323, 324, 325, 396, 397.
- `car_horn`: 308, 309.
- `glass_breaking`: 441, 442, 443.
- `clock_alarm`: 395.
- `clapping`: 63, 67.
- `crying_baby`: 22, 23.
- `footsteps`: 53.

## Đối chiếu 68 khoảng chèn

| Tệp | Nhóm | Đáp án (s) | Khoảng dự đoán giao nhau (s) | Phủ nhiều nhất | IoU đủ nửa mốc | Kết quả |
|---|---|---|---|---:|---:|---|
| complex_01.wav | rain | 0–22 | 0–22 | 100.0% | 1.00 | Đúng |
| complex_01.wav | wind | 0–22 | — | 0.0% | 0.00 | Hụt |
| complex_01.wav | dog | 4–7 | 2–10 | 100.0% | 0.38 | Đúng |
| complex_01.wav | car_horn | 11–13 | 8–14 | 100.0% | 0.33 | Đúng |
| complex_01.wav | footsteps | 19–21.5 | — | 0.0% | 0.00 | Hụt |
| complex_02.wav | keyboard_typing | 0–24 | — | 0.0% | 0.00 | Hụt |
| complex_02.wav | pouring_water | 0–24 | 0–6, 9–13, 16–24 | 33.3% | 0.00 | Hụt |
| complex_02.wav | siren | 5.5–8.5 | 4–8 | 83.3% | 0.56 | Đúng |
| complex_02.wav | glass_breaking | 15.5–17.5 | 12–20 | 100.0% | 0.25 | Đúng |
| complex_02.wav | clapping | 21–23 | — | 0.0% | 0.00 | Hụt |
| complex_03.wav | thunderstorm | 0–21 | 0–21 | 100.0% | 1.00 | Đúng |
| complex_03.wav | rain | 0–21 | 0–21 | 100.0% | 1.00 | Đúng |
| complex_03.wav | cat | 3–5 | 3–6 | 100.0% | 0.67 | Đúng |
| complex_03.wav | chirping_birds | 9.5–12 | 6–15 | 100.0% | 0.28 | Đúng |
| complex_03.wav | crying_baby | 16–19 | 16–20 | 100.0% | 0.75 | Đúng |
| complex_04.wav | pouring_water | 0–23 | 0–2, 3–5, 7–9, 11–13, 16–22 | 26.1% | 0.00 | Hụt |
| complex_04.wav | wind | 0–23 | — | 0.0% | 0.00 | Hụt |
| complex_04.wav | clock_alarm | 5–8 | — | 0.0% | 0.00 | Hụt |
| complex_04.wav | footsteps | 12–14.5 | — | 0.0% | 0.00 | Hụt |
| complex_04.wav | dog | 19.5–22 | 18–23 | 100.0% | 0.50 | Đúng |
| complex_05.wav | keyboard_typing | 0–25 | 0–12, 16–20, 23–25 | 48.0% | 0.00 | Hụt |
| complex_05.wav | thunderstorm | 0–25 | 0–4, 8–10, 16–22 | 24.0% | 0.00 | Hụt |
| complex_05.wav | clapping | 4–6.5 | — | 0.0% | 0.00 | Hụt |
| complex_05.wav | siren | 11.5–15.5 | 10–16 | 100.0% | 0.67 | Đúng |
| complex_05.wav | glass_breaking | 22–24 | 20–25 | 100.0% | 0.40 | Đúng |
| complex_06.wav | rain | 0–20 | 0–8, 10–20 | 50.0% | 0.50 | Đúng |
| complex_06.wav | wind | 0–20 | — | 0.0% | 0.00 | Hụt |
| complex_06.wav | dog | 6–10 | 4–12 | 100.0% | 0.50 | Đúng |
| complex_06.wav | siren | 7–11.5 | 4–12 | 100.0% | 0.56 | Đúng |
| complex_06.wav | car_horn | 8–10 | — | 0.0% | 0.00 | Hụt |
| complex_07.wav | wind | 0–20 | — | 0.0% | 0.00 | Hụt |
| complex_07.wav | cat | 6–9 | — | 0.0% | 0.00 | Hụt |
| complex_07.wav | crying_baby | 7–11 | 6–14 | 100.0% | 0.50 | Đúng |
| complex_07.wav | glass_breaking | 8–10 | — | 0.0% | 0.00 | Hụt |
| complex_08.wav | pouring_water | 0–20 | 0–8, 11–13, 14–18 | 40.0% | 0.00 | Hụt |
| complex_08.wav | keyboard_typing | 0–20 | — | 0.0% | 0.00 | Hụt |
| complex_08.wav | clock_alarm | 7–11 | — | 0.0% | 0.00 | Hụt |
| complex_08.wav | clapping | 8–11 | — | 0.0% | 0.00 | Hụt |
| complex_08.wav | footsteps | 9.5–13 | — | 0.0% | 0.00 | Hụt |
| complex_09.wav | thunderstorm | 0–20 | 0–6, 10–20 | 50.0% | 0.50 | Đúng |
| complex_09.wav | chirping_birds | 6–9.5 | 4–10 | 100.0% | 0.58 | Đúng |
| complex_09.wav | glass_breaking | 8–10 | 7–10 | 100.0% | 0.67 | Đúng |
| complex_09.wav | car_horn | 9–11 | 9–11 | 100.0% | 1.00 | Đúng |
| complex_10.wav | rain | 0–20 | 0–10, 12–20 | 50.0% | 0.50 | Đúng |
| complex_10.wav | keyboard_typing | 0–20 | — | 0.0% | 0.00 | Hụt |
| complex_10.wav | siren | 6–11 | 4–12 | 100.0% | 0.62 | Đúng |
| complex_10.wav | dog | 8–11.5 | 7–14 | 100.0% | 0.50 | Đúng |
| complex_10.wav | crying_baby | 10–14 | 10–16 | 100.0% | 0.67 | Đúng |
| complex_11.wav | rain | 0–19 | 0–19 | 100.0% | 1.00 | Đúng |
| complex_11.wav | cat | 0.5–2 | — | 0.0% | 0.00 | Hụt |
| complex_11.wav | dog | 9.5–11.5 | 6–14 | 100.0% | 0.25 | Đúng |
| complex_11.wav | glass_breaking | 16.5–19 | 15–18 | 60.0% | 0.38 | Đúng |
| complex_12.wav | thunderstorm | 0–22 | 0–20 | 90.9% | 0.91 | Đúng |
| complex_12.wav | clapping | 1–2.5 | — | 0.0% | 0.00 | Hụt |
| complex_12.wav | chirping_birds | 10–12 | 8–14 | 100.0% | 0.33 | Đúng |
| complex_12.wav | car_horn | 19–21.5 | 16–22 | 100.0% | 0.42 | Đúng |
| complex_13.wav | pouring_water | 0–24 | — | 0.0% | 0.00 | Hụt |
| complex_13.wav | crying_baby | 2–3.5 | 1–3 | 66.7% | 0.40 | Đúng |
| complex_13.wav | clock_alarm | 11.5–13.5 | — | 0.0% | 0.00 | Hụt |
| complex_13.wav | footsteps | 21–23.5 | — | 0.0% | 0.00 | Hụt |
| complex_14.wav | wind | 0–24 | — | 0.0% | 0.00 | Hụt |
| complex_14.wav | glass_breaking | 0.5–2 | 0–4 | 100.0% | 0.38 | Đúng |
| complex_14.wav | siren | 10.5–12.5 | 8–14 | 100.0% | 0.33 | Đúng |
| complex_14.wav | dog | 21–23 | 18–24 | 100.0% | 0.33 | Đúng |
| complex_15.wav | keyboard_typing | 0–25 | 0–22 | 88.0% | 0.88 | Đúng |
| complex_15.wav | cat | 1.5–3 | 0–6 | 100.0% | 0.25 | Đúng |
| complex_15.wav | footsteps | 12–14 | — | 0.0% | 0.00 | Hụt |
| complex_15.wav | chirping_birds | 22.5–25 | 20–25 | 100.0% | 0.50 | Đúng |
