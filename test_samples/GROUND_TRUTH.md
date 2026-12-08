# Đáp án đối chiếu bộ kiểm thử âm thanh

Bộ gồm **5 tệp đơn giản + 15 tệp phức tạp**. Tất cả là WAV PCM 24 bit, một kênh, 16 kHz. Mức đỉnh đích là 0,90, khoảng −0,92 dBFS.

Bảng ghi **nhãn nguồn đã trộn**, không khẳng định bản thu ESC-50 không chứa âm phụ. Các nhãn AudioSet liệt kê là nhãn chính hoặc nhãn liên quan dùng để đối chiếu, không yêu cầu mô hình đoán tất cả. Khoảng ghi theo trục thời gian của tệp đầu ra, tính từ lúc vào đến hết đoạn giảm âm. Mốc có phần thập phân khi sự kiện bắt đầu hoặc kết thúc giữa giây. Dòng thời gian mô hình dùng cửa sổ 4 giây và bước 2 giây, có thể bao rộng hơn khoảng chèn.

## 20 tệp và nhãn đối chiếu

| Tệp | Độ khó | Thời lượng | Nhãn nguồn và nhãn đối chiếu AudioSet |
|---|---|---:|---|
| [simple_01_dog.wav](01_simple/simple_01_dog.wav) | Simple | 5 giây | **Chó sủa** (dog) → 74 Dog; 75 Bark; 78 Bow-wow |
| [simple_02_siren.wav](01_simple/simple_02_siren.wav) | Simple | 5 giây | **Còi hú** (siren) → 396 Siren |
| [simple_03_rain.wav](01_simple/simple_03_rain.wav) | Simple | 5 giây | **Mưa** (rain) → 289 Rain; 290 Raindrop; 291 Rain on surface |
| [simple_04_glass_breaking.wav](01_simple/simple_04_glass_breaking.wav) | Simple | 5 giây | **Kính vỡ** (glass_breaking) → 443 Shatter; 441 Glass |
| [simple_05_keyboard.wav](01_simple/simple_05_keyboard.wav) | Simple | 5 giây | **Gõ bàn phím** (keyboard_typing) → 386 Computer keyboard; 384 Typing |
| [complex_01.wav](02_complex/complex_01.wav) | Complex - Kịch bản A | 22 giây | **Mưa** (rain) → 289 Rain; 290 Raindrop; 291 Rain on surface<br>**Gió** (wind) → 283 Wind; 285 Wind noise (microphone)<br>**Chó sủa** (dog) → 74 Dog; 75 Bark; 78 Bow-wow<br>**Còi ô tô** (car_horn) → 308 Vehicle horn, car horn, honking<br>**Bước chân** (footsteps) → 53 Walk, footsteps |
| [complex_02.wav](02_complex/complex_02.wav) | Complex - Kịch bản A | 24 giây | **Gõ bàn phím** (keyboard_typing) → 386 Computer keyboard; 384 Typing<br>**Rót nước** (pouring_water) → 449 Pour; 445 Splash, splatter<br>**Còi hú** (siren) → 396 Siren<br>**Kính vỡ** (glass_breaking) → 443 Shatter; 441 Glass<br>**Vỗ tay** (clapping) → 63 Clapping; 67 Applause |
| [complex_03.wav](02_complex/complex_03.wav) | Complex - Kịch bản A | 21 giây | **Giông sấm** (thunderstorm) → 286 Thunderstorm; 287 Thunder<br>**Mưa** (rain) → 289 Rain; 290 Raindrop; 291 Rain on surface<br>**Mèo kêu** (cat) → 81 Cat; 83 Meow<br>**Chim hót** (chirping_birds) → 112 Bird vocalization, bird call, bird song; 113 Chirp, tweet<br>**Em bé khóc** (crying_baby) → 23 Baby cry, infant cry; 22 Crying, sobbing |
| [complex_04.wav](02_complex/complex_04.wav) | Complex - Kịch bản A | 23 giây | **Rót nước** (pouring_water) → 449 Pour; 445 Splash, splatter<br>**Gió** (wind) → 283 Wind; 285 Wind noise (microphone)<br>**Chuông báo thức** (clock_alarm) → 395 Alarm clock<br>**Bước chân** (footsteps) → 53 Walk, footsteps<br>**Chó sủa** (dog) → 74 Dog; 75 Bark; 78 Bow-wow |
| [complex_05.wav](02_complex/complex_05.wav) | Complex - Kịch bản A | 25 giây | **Gõ bàn phím** (keyboard_typing) → 386 Computer keyboard; 384 Typing<br>**Giông sấm** (thunderstorm) → 286 Thunderstorm; 287 Thunder<br>**Vỗ tay** (clapping) → 63 Clapping; 67 Applause<br>**Còi hú** (siren) → 396 Siren<br>**Kính vỡ** (glass_breaking) → 443 Shatter; 441 Glass |
| [complex_06.wav](02_complex/complex_06.wav) | Complex - Kịch bản B | 20 giây | **Mưa** (rain) → 289 Rain; 290 Raindrop; 291 Rain on surface<br>**Gió** (wind) → 283 Wind; 285 Wind noise (microphone)<br>**Chó sủa** (dog) → 74 Dog; 75 Bark; 78 Bow-wow<br>**Còi hú** (siren) → 396 Siren<br>**Còi ô tô** (car_horn) → 308 Vehicle horn, car horn, honking |
| [complex_07.wav](02_complex/complex_07.wav) | Complex - Kịch bản B | 20 giây | **Gió** (wind) → 283 Wind; 285 Wind noise (microphone)<br>**Mèo kêu** (cat) → 81 Cat; 83 Meow<br>**Em bé khóc** (crying_baby) → 23 Baby cry, infant cry; 22 Crying, sobbing<br>**Kính vỡ** (glass_breaking) → 443 Shatter; 441 Glass |
| [complex_08.wav](02_complex/complex_08.wav) | Complex - Kịch bản B | 20 giây | **Rót nước** (pouring_water) → 449 Pour; 445 Splash, splatter<br>**Gõ bàn phím** (keyboard_typing) → 386 Computer keyboard; 384 Typing<br>**Chuông báo thức** (clock_alarm) → 395 Alarm clock<br>**Vỗ tay** (clapping) → 63 Clapping; 67 Applause<br>**Bước chân** (footsteps) → 53 Walk, footsteps |
| [complex_09.wav](02_complex/complex_09.wav) | Complex - Kịch bản B | 20 giây | **Giông sấm** (thunderstorm) → 286 Thunderstorm; 287 Thunder<br>**Chim hót** (chirping_birds) → 112 Bird vocalization, bird call, bird song; 113 Chirp, tweet<br>**Kính vỡ** (glass_breaking) → 443 Shatter; 441 Glass<br>**Còi ô tô** (car_horn) → 308 Vehicle horn, car horn, honking |
| [complex_10.wav](02_complex/complex_10.wav) | Complex - Kịch bản B | 20 giây | **Mưa** (rain) → 289 Rain; 290 Raindrop; 291 Rain on surface<br>**Gõ bàn phím** (keyboard_typing) → 386 Computer keyboard; 384 Typing<br>**Còi hú** (siren) → 396 Siren<br>**Chó sủa** (dog) → 74 Dog; 75 Bark; 78 Bow-wow<br>**Em bé khóc** (crying_baby) → 23 Baby cry, infant cry; 22 Crying, sobbing |
| [complex_11.wav](02_complex/complex_11.wav) | Complex - Kịch bản C | 19 giây | **Mưa** (rain) → 289 Rain; 290 Raindrop; 291 Rain on surface<br>**Mèo kêu** (cat) → 81 Cat; 83 Meow<br>**Chó sủa** (dog) → 74 Dog; 75 Bark; 78 Bow-wow<br>**Kính vỡ** (glass_breaking) → 443 Shatter; 441 Glass |
| [complex_12.wav](02_complex/complex_12.wav) | Complex - Kịch bản C | 22 giây | **Giông sấm** (thunderstorm) → 286 Thunderstorm; 287 Thunder<br>**Vỗ tay** (clapping) → 63 Clapping; 67 Applause<br>**Chim hót** (chirping_birds) → 112 Bird vocalization, bird call, bird song; 113 Chirp, tweet<br>**Còi ô tô** (car_horn) → 308 Vehicle horn, car horn, honking |
| [complex_13.wav](02_complex/complex_13.wav) | Complex - Kịch bản C | 24 giây | **Rót nước** (pouring_water) → 449 Pour; 445 Splash, splatter<br>**Em bé khóc** (crying_baby) → 23 Baby cry, infant cry; 22 Crying, sobbing<br>**Chuông báo thức** (clock_alarm) → 395 Alarm clock<br>**Bước chân** (footsteps) → 53 Walk, footsteps |
| [complex_14.wav](02_complex/complex_14.wav) | Complex - Kịch bản C | 24 giây | **Gió** (wind) → 283 Wind; 285 Wind noise (microphone)<br>**Kính vỡ** (glass_breaking) → 443 Shatter; 441 Glass<br>**Còi hú** (siren) → 396 Siren<br>**Chó sủa** (dog) → 74 Dog; 75 Bark; 78 Bow-wow |
| [complex_15.wav](02_complex/complex_15.wav) | Complex - Kịch bản C | 25 giây | **Gõ bàn phím** (keyboard_typing) → 386 Computer keyboard; 384 Typing<br>**Mèo kêu** (cat) → 81 Cat; 83 Meow<br>**Bước chân** (footsteps) → 53 Walk, footsteps<br>**Chim hót** (chirping_birds) → 112 Bird vocalization, bird call, bird song; 113 Chirp, tweet |

## Dòng thời gian của 15 bản trộn

Biên độ là hệ số tuyến tính áp dụng sau khi chuẩn hóa đỉnh từng nguồn và trước khi chuẩn hóa toàn bản trộn. Đây không phải SNR hoặc số đo độ to cảm nhận. Nguồn nền lặp với mối nối chồng 120 ms. Sự kiện dùng đoạn liền nhau có năng lượng cao rồi làm mềm hai đầu. “Sự kiện đè” là sự kiện chèn sau và chồng thời gian với ít nhất một sự kiện trước đó.

| Tệp | Nhãn | Khoảng chèn | Mức độ | Biên độ trước chuẩn hóa | Lên/xuống tiếng mỗi đầu |
|---|---|---|---|---:|---:|
| complex_01.wav | Mưa (rain) | 00:00 – 00:22 | Nền | 0.42 | 0.08 giây |
| complex_01.wav | Gió (wind) | 00:00 – 00:22 | Nền | 0.37 | 0.08 giây |
| complex_01.wav | Chó sủa (dog) | 00:04 – 00:07 | Sự kiện chính | 0.80 | 0.08 giây |
| complex_01.wav | Còi ô tô (car_horn) | 00:11 – 00:13 | Sự kiện chính | 0.68 | 0.08 giây |
| complex_01.wav | Bước chân (footsteps) | 00:19 – 00:21.5 | Sự kiện chính | 0.70 | 0.08 giây |
| complex_02.wav | Gõ bàn phím (keyboard_typing) | 00:00 – 00:24 | Nền | 0.38 | 0.08 giây |
| complex_02.wav | Rót nước (pouring_water) | 00:00 – 00:24 | Nền | 0.44 | 0.08 giây |
| complex_02.wav | Còi hú (siren) | 00:05.5 – 00:08.5 | Sự kiện chính | 0.72 | 0.08 giây |
| complex_02.wav | Kính vỡ (glass_breaking) | 00:15.5 – 00:17.5 | Sự kiện chính | 0.76 | 0.08 giây |
| complex_02.wav | Vỗ tay (clapping) | 00:21 – 00:23 | Sự kiện chính | 0.70 | 0.08 giây |
| complex_03.wav | Giông sấm (thunderstorm) | 00:00 – 00:21 | Nền | 0.40 | 0.08 giây |
| complex_03.wav | Mưa (rain) | 00:00 – 00:21 | Nền | 0.36 | 0.08 giây |
| complex_03.wav | Mèo kêu (cat) | 00:03 – 00:05 | Sự kiện chính | 0.70 | 0.08 giây |
| complex_03.wav | Chim hót (chirping_birds) | 00:09.5 – 00:12 | Sự kiện chính | 0.66 | 0.08 giây |
| complex_03.wav | Em bé khóc (crying_baby) | 00:16 – 00:19 | Sự kiện chính | 0.74 | 0.08 giây |
| complex_04.wav | Rót nước (pouring_water) | 00:00 – 00:23 | Nền | 0.39 | 0.08 giây |
| complex_04.wav | Gió (wind) | 00:00 – 00:23 | Nền | 0.43 | 0.08 giây |
| complex_04.wav | Chuông báo thức (clock_alarm) | 00:05 – 00:08 | Sự kiện chính | 0.70 | 0.08 giây |
| complex_04.wav | Bước chân (footsteps) | 00:12 – 00:14.5 | Sự kiện chính | 0.72 | 0.08 giây |
| complex_04.wav | Chó sủa (dog) | 00:19.5 – 00:22 | Sự kiện chính | 0.78 | 0.08 giây |
| complex_05.wav | Gõ bàn phím (keyboard_typing) | 00:00 – 00:25 | Nền | 0.36 | 0.08 giây |
| complex_05.wav | Giông sấm (thunderstorm) | 00:00 – 00:25 | Nền | 0.45 | 0.08 giây |
| complex_05.wav | Vỗ tay (clapping) | 00:04 – 00:06.5 | Sự kiện chính | 0.69 | 0.08 giây |
| complex_05.wav | Còi hú (siren) | 00:11.5 – 00:15.5 | Sự kiện chính | 0.74 | 0.08 giây |
| complex_05.wav | Kính vỡ (glass_breaking) | 00:22 – 00:24 | Sự kiện chính | 0.72 | 0.08 giây |
| complex_06.wav | Mưa (rain) | 00:00 – 00:20 | Nền | 0.39 | 0.08 giây |
| complex_06.wav | Gió (wind) | 00:00 – 00:20 | Nền | 0.32 | 0.08 giây |
| complex_06.wav | Chó sủa (dog) | 00:06 – 00:10 | Sự kiện chính | 0.76 | 0.75 giây |
| complex_06.wav | Còi hú (siren) | 00:07 – 00:11.5 | Sự kiện đè | 0.83 | 0.75 giây |
| complex_06.wav | Còi ô tô (car_horn) | 00:08 – 00:10 | Sự kiện đè | 0.86 | 0.60 giây |
| complex_07.wav | Gió (wind) | 00:00 – 00:20 | Nền | 0.47 | 0.08 giây |
| complex_07.wav | Mèo kêu (cat) | 00:06 – 00:09 | Sự kiện chính | 0.77 | 0.75 giây |
| complex_07.wav | Em bé khóc (crying_baby) | 00:07 – 00:11 | Sự kiện đè | 0.86 | 0.75 giây |
| complex_07.wav | Kính vỡ (glass_breaking) | 00:08 – 00:10 | Sự kiện đè | 0.81 | 0.60 giây |
| complex_08.wav | Rót nước (pouring_water) | 00:00 – 00:20 | Nền | 0.42 | 0.08 giây |
| complex_08.wav | Gõ bàn phím (keyboard_typing) | 00:00 – 00:20 | Nền | 0.33 | 0.08 giây |
| complex_08.wav | Chuông báo thức (clock_alarm) | 00:07 – 00:11 | Sự kiện chính | 0.78 | 0.75 giây |
| complex_08.wav | Vỗ tay (clapping) | 00:08 – 00:11 | Sự kiện đè | 0.75 | 0.75 giây |
| complex_08.wav | Bước chân (footsteps) | 00:09.5 – 00:13 | Sự kiện đè | 0.71 | 0.75 giây |
| complex_09.wav | Giông sấm (thunderstorm) | 00:00 – 00:20 | Nền | 0.48 | 0.08 giây |
| complex_09.wav | Chim hót (chirping_birds) | 00:06 – 00:09.5 | Sự kiện chính | 0.73 | 0.75 giây |
| complex_09.wav | Kính vỡ (glass_breaking) | 00:08 – 00:10 | Sự kiện đè | 0.84 | 0.60 giây |
| complex_09.wav | Còi ô tô (car_horn) | 00:09 – 00:11 | Sự kiện đè | 0.86 | 0.60 giây |
| complex_10.wav | Mưa (rain) | 00:00 – 00:20 | Nền | 0.44 | 0.08 giây |
| complex_10.wav | Gõ bàn phím (keyboard_typing) | 00:00 – 00:20 | Nền | 0.32 | 0.08 giây |
| complex_10.wav | Còi hú (siren) | 00:06 – 00:11 | Sự kiện chính | 0.68 | 0.75 giây |
| complex_10.wav | Chó sủa (dog) | 00:08 – 00:11.5 | Sự kiện đè | 0.80 | 0.75 giây |
| complex_10.wav | Em bé khóc (crying_baby) | 00:10 – 00:14 | Sự kiện đè | 0.77 | 0.75 giây |
| complex_11.wav | Mưa (rain) | 00:00 – 00:19 | Nền | 0.60 | 0.08 giây |
| complex_11.wav | Mèo kêu (cat) | 00:00.5 – 00:02 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_11.wav | Chó sủa (dog) | 00:09.5 – 00:11.5 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_11.wav | Kính vỡ (glass_breaking) | 00:16.5 – 00:19 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_12.wav | Giông sấm (thunderstorm) | 00:00 – 00:22 | Nền | 0.60 | 0.08 giây |
| complex_12.wav | Vỗ tay (clapping) | 00:01 – 00:02.5 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_12.wav | Chim hót (chirping_birds) | 00:10 – 00:12 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_12.wav | Còi ô tô (car_horn) | 00:19 – 00:21.5 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_13.wav | Rót nước (pouring_water) | 00:00 – 00:24 | Nền | 0.60 | 0.08 giây |
| complex_13.wav | Em bé khóc (crying_baby) | 00:02 – 00:03.5 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_13.wav | Chuông báo thức (clock_alarm) | 00:11.5 – 00:13.5 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_13.wav | Bước chân (footsteps) | 00:21 – 00:23.5 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_14.wav | Gió (wind) | 00:00 – 00:24 | Nền | 0.60 | 0.08 giây |
| complex_14.wav | Kính vỡ (glass_breaking) | 00:00.5 – 00:02 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_14.wav | Còi hú (siren) | 00:10.5 – 00:12.5 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_14.wav | Chó sủa (dog) | 00:21 – 00:23 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_15.wav | Gõ bàn phím (keyboard_typing) | 00:00 – 00:25 | Nền | 0.60 | 0.08 giây |
| complex_15.wav | Mèo kêu (cat) | 00:01.5 – 00:03 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_15.wav | Bước chân (footsteps) | 00:12 – 00:14 | Sự kiện chính | 0.65 | 0.08 giây |
| complex_15.wav | Chim hót (chirping_birds) | 00:22.5 – 00:25 | Sự kiện chính | 0.65 | 0.08 giây |

## Hệ số đỉnh sau khi cộng bản trộn

| Tệp phức tạp | Hệ số chuẩn hóa toàn bản trộn |
|---|---:|
| complex_01.wav | 0.89236 |
| complex_02.wav | 1.02341 |
| complex_03.wav | 0.98732 |
| complex_04.wav | 0.86973 |
| complex_05.wav | 0.86861 |
| complex_06.wav | 0.71305 |
| complex_07.wav | 0.92007 |
| complex_08.wav | 1.02662 |
| complex_09.wav | 0.99803 |
| complex_10.wav | 0.95166 |
| complex_11.wav | 1.15139 |
| complex_12.wav | 0.77588 |
| complex_13.wav | 1.18923 |
| complex_14.wav | 0.85862 |
| complex_15.wav | 1.30204 |

## 15 nguồn và khả năng tái lập

Nguồn chính thức: [ESC-50 của Karol J. Piczak](https://github.com/karolpiczak/ESC-50) và [ghi công cho từng bản thu](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE). ESC-50 dùng CC BY-NC 3.0; các clip thuộc ESC-10 dùng CC BY theo tài liệu kho dữ liệu. Vì bộ kiểm thử có cả hai loại clip, hãy dùng các bản trộn cho học tập và demo phi thương mại.

Mã SHA-256 metadata: `ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246`.

| Nhóm | WAV đã tải từ ESC-50 | Nguồn Freesound | Thuộc ESC-10 | SHA-256 của WAV gốc |
|---|---|---|---|---|
| rain | [5-181766-A-10.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-181766-A-10.wav) | [181766](https://freesound.org/s/181766/) | Có | `608fcc0bef32512e2a984c7d3d2cac8ea161f6337ec0056850a6d34f07f8db35` |
| thunderstorm | [5-156999-A-19.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-156999-A-19.wav) | [156999](https://freesound.org/s/156999/) | Không | `1c612563515cd4cde24c16a25fe1060958a83adb8c0768cc36b901fe78993826` |
| pouring_water | [5-205589-A-17.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-205589-A-17.wav) | [205589](https://freesound.org/s/205589/) | Không | `cdaf920749710c45af9e15dfc9dc87be1b330e4b3299b1cdebb9165b442912a5` |
| wind | [5-117773-A-16.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-117773-A-16.wav) | [117773](https://freesound.org/s/117773/) | Không | `d14a14512b9d39a4be54b218136bf188336f7798a193fd20623e4fdafa5fdf18` |
| keyboard_typing | [5-205090-A-32.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-205090-A-32.wav) | [205090](https://freesound.org/s/205090/) | Không | `5a8f193f14fa649248b1d645ce6dae97f5c105015b3351ffaf86406e998c36d3` |
| dog | [5-203128-A-0.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-203128-A-0.wav) | [203128](https://freesound.org/s/203128/) | Có | `435e476d5d429aa1cc51c23c9b5e5f8f472faf022846996ade18a457621d0552` |
| cat | [5-169983-A-5.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-169983-A-5.wav) | [169983](https://freesound.org/s/169983/) | Không | `a473f44b79e20f2797d6e69a87c1a97472083b46a0632e65aec1201992c123b8` |
| chirping_birds | [5-242490-A-14.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-242490-A-14.wav) | [242490](https://freesound.org/s/242490/) | Không | `101ad1a679e4de3a874bc9402d535cfdf56fa79152fac06d2913a98616eb217b` |
| siren | [5-117118-A-42.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-117118-A-42.wav) | [117118](https://freesound.org/s/117118/) | Không | `79cbdaf2156d7af410fe97a5c131ee6f46f2f7a99f4051fadd01e931ad8c9e14` |
| car_horn | [5-179860-A-43.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-179860-A-43.wav) | [179860](https://freesound.org/s/179860/) | Không | `9be96b2f8cd6a81053fea7e8be03a5936070490ce3b193b47936140536c0a3c2` |
| glass_breaking | [5-221528-A-39.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-221528-A-39.wav) | [221528](https://freesound.org/s/221528/) | Không | `f4796e4ec53c1dee2257365e58ff5ab75cf37d9a813f07b681927e85ee472cde` |
| clock_alarm | [5-210612-A-37.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-210612-A-37.wav) | [210612](https://freesound.org/s/210612/) | Không | `c08a0615afcfbe6b30ba536eeb3cc555d4bd25580a36f12f8b32330b83228dfb` |
| clapping | [5-209989-A-22.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-209989-A-22.wav) | [209989](https://freesound.org/s/209989/) | Không | `541bf9f04ee89bb9a6e1ac1780e2bc0715d60d2343329d4d4f092c36d1adc4aa` |
| crying_baby | [5-151085-A-20.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-151085-A-20.wav) | [151085](https://freesound.org/s/151085/) | Có | `e46d87b3673136a4d97b42f0ac6411ed299075bb2c88d61f7c456c0afe6804db` |
| footsteps | [5-234263-A-25.wav](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/5-234263-A-25.wav) | [234263](https://freesound.org/s/234263/) | Không | `b83813a8a07ac187c280204b4ac4a015c0cff5a84bf5a7b7e3aa03b6e726910d` |
