# Báo cáo thực hành Day 18

**Mã số:** 2A202603152

**Link fork GitHub:** https://github.com/quangthang311/K5-L2L3-Lab-Day18-DinhQuangThang-2A202603152-DomainGap-Augmentation

**Môi trường train:** máy cá nhân, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), CUDA 12.4

## 1. Dữ liệu và rà nhãn

Sau khi chạy `python scripts/lab.py labels`, tôi đối chiếu nhãn của YOLO26x với hai ảnh tổng hợp `results/test_labels.jpg` và `results/train_labels.jpg`, sau đó xem lại từng ảnh có box đáng ngờ.

Trên `test_real` có 24 ảnh, nhãn cuối cùng gồm 107 box `car` và 25 box `person`. So với nhãn gán sẵn, tôi giữ 130 box, thêm 2 box, xóa 13 box và không chỉnh box nào sang lớp khác. Với `real_train`, 30 ảnh sau rà có 136 `car` và 12 `person`; kết quả là giữ 146 box, thêm 2 và xóa 31, cũng không có box nào được chỉnh lớp.

Đa số box bị xóa là do mô hình tự gán nhầm vật thể không thuộc hai lớp. Phản chiếu ở mép dưới ảnh, gần vị trí gắn camera trên nóc xe, thường bị nhận thành xe; lỗi này xuất hiện ở `r045.jpg`, `r047.jpg` và `r049.jpg` của `real_train`, còn `r019.jpg` và `r030.jpg` của `test_real` cũng gặp trường hợp tương tự. Một số người đi xe đạp như ở `r011.jpg`, `r012.jpg`, `r025.jpg`, `r031.jpg` và `r033.jpg` đã bị mô hình coi là người đi bộ, trong khi biển báo ở `r031.jpg` cũng từng được tạo box `car`. Ngoài ra, mô hình bỏ sót người đứng trong bóng tối hoặc chen sát nhau ở `r015.jpg`, `r021.jpg` và `r058.jpg`; ở `r077.jpg`, cửa kính sau xe bị vẽ thêm thành một chiếc xe thứ hai. Tập ảnh khó nhất là `r058.jpg`: ba người đứng sát nhau, phần thân trên mờ do ẩn danh nên khi rà nhãn tôi phóng hình lớn để xác định từng ranh giới thay vì chỉ nhận phần chân.

## 2. Baseline và domain gap

Kết quả chạy hai baseline được lấy trực tiếp từ bảng `compare`:

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 44.2 | 60.4 | 28.1 | 75.8 |
| synth_only | 34.5 | 40.2 | 28.7 | 97.3 |

Mô hình chỉ train trên ảnh mô phỏng đạt 97.3 AP50 trên `test_synth`, nhưng xuống còn 34.5 trên `test_real`. Khoảng cách tương ứng là 62.8 điểm AP50. Ở baseline này, recall trên ảnh thật chỉ đạt 26.5%, cho thấy mô hình thiếu nhiều vật thể ngoài miền mô phỏng thay vì chỉ đoán sai lớp.

Tôi kiểm tra `results/synth_only_misses.jpg` để xem những trường hợp bị bỏ sót. Trong `r028.jpg`, mô hình không phát hiện các xe đỗ hai bên đường, chiếc xe bán tải trắng ở góc phải và một số người đi xa. Ở `r015.jpg`, xe bán tải giữa đường cùng hai người đi bộ trên vỉa hè trái bị bỏ qua. Còn ở `r011.jpg`, mô hình không bắt được xe tải thùng và nhiều xe nhỏ phía xa. Nhìn chung, ảnh thật ngoài trời có ánh sáng gắt, bóng cây, vật che khuất và nhiều vật thể chen nhau, trong khi ảnh CARLA nhìn đơn giản hơn, vật thể ít và rải rác hơn.

## 3. Quá trình thử nghiệm

Toàn bộ lượt chạy dùng `seed = 0`. Sau lượt đầu, tôi cũng không sửa `scripts/augment.py`; các thay đổi trong report chỉ là cấu hình thí nghiệm.

Trong `data/synth.csv`, tập 448 ảnh synthetic gồm 224 ảnh ban đêm và 224 ảnh ban ngày. Tôi ghi lại từng thay đổi theo kết quả thực tế thay vì chọn cấu hình chỉ dựa trên hình ảnh mẫu.

1. **`thu1` — 30 thật + 200 synthetic, không augmentation, 400 bước:** Ban đầu tôi muốn kiểm tra liệu thêm synthetic có giúp mô hình nhận hai lớp ổn hơn hay không. Sau khi train, AP50 thật tăng từ 44.2 của `real_only` lên 53.7 (`car` 67.7, `person` 39.7). Kết quả này có tiến bộ nhưng vẫn chưa đủ, nên tôi thử giảm synthetic để xem tỉ lệ dữ liệu có ảnh hưởng lớn.

2. **`thu2` — 30 thật + 100 synthetic, không augmentation, 400 bước:** Giả thuyết là nếu synthetic gây lệch miền, dùng ít synthetic hơn có thể ổn hơn. AP50 thật chỉ đạt 49.5 (`car` 64.5, `person` 34.5), thấp hơn `thu1` khoảng 4.2 điểm. Vì giảm dữ liệu synthetic làm cả hai lớp giảm, lượt này chưa chứng minh giả thuyết ban đầu; tôi quay lại dùng 200 synthetic và thêm augmentation cơ bản.

3. **`thu3` — 30 thật + 200 synthetic, augmentation đơn giản, 400 bước:** Tôi bật `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.4`, `hsv_v: 0.3`, `translate: 0.1` và `scale: 0.3`. Mục tiêu là tạo thêm thay đổi nhẹ về hướng, màu và kích thước vật thể. AP50 thật đạt 55.1 (`car` 71.2, `person` 39.0; Recall 56.8%). Vì đã cải thiện hơn `thu1`, tôi giữ 200 synthetic và chuyển sang thử cân bằng miền bằng cách loại ảnh đêm cùng lặp ảnh thật.

4. **`thu4` — 90 thật + 200 synthetic ban ngày, augmentation đơn giản, 400 bước:** Ở lượt này tôi chọn tất cả 224 ảnh synthetic có `night: 0` nhưng `lab` chỉ dùng 200 ảnh theo cấu hình, đồng thời lặp `real_train` 3 lần để tạo 90 lượt ảnh thật. Chạy `thu4` cho kết quả cao nhất trên ảnh thật: AP50 62.8, trong đó `car` đạt 70.7 và `person` đạt 54.9; Recall là 57.6%, Precision 73.8%. Khi xem `results/thu4_batch.jpg`, màu sắc và box vẫn tự nhiên sau lật cũng như dịch/thu phóng. Tôi quyết định thử augmentation nâng cao ở lượt kế để xem mức độ phức tạp hơn có tiếp tục giúp hay không.

5. **`thu5` — 90 thật + 200 synthetic + 200 synthetic augmented, 600 bước:** Đây là lần thử mosaic, mixup và augmentation offline. Cấu hình là `mosaic: 0.8`, `mixup: 0.1`, `copies: 1`, `apply_to: "synth"`, `style: "fda"`, `paste_car: 4` và `paste_person: 2`. AP50 thật giảm còn 53.1 (`car` 68.0, `person` 38.3). Trong `results/thu5_augmented.jpg` và `results/thu5_batch.jpg`, FDA tạo quầng màu dễ thấy trên mặt đường và một số xe dán vào vị trí không hợp lý. `copies: 1` cũng làm số ảnh synthetic tổng cộng tăng gấp đôi. Vì kết quả kém hơn `thu4` và ảnh sau biến đổi có nhiễu rõ ràng, tôi loại FDA/paste và quay lại bộ dữ liệu sạch.

6. **`thu6` — 90 thật + 200 synthetic ban ngày, `imgsz: 640`, `freeze: 5`, 800 bước:** Với dữ liệu của `thu4`, tôi tăng độ phân giải và cho train ít tầng backbone hơn. Giả thuyết là ảnh lớn hơn sẽ bắt tốt vật thể nhỏ, nhưng AP50 thật chỉ đạt 60.9 (`car` 69.0, `person` 52.8). Recall 59.1% là cao nhất trong các lượt, còn Precision 78.0% cũng cao hơn `thu4`; tuy nhiên AP50 tổng thấp hơn. Vì cải thiện recall không bù được mức giảm AP50, tôi chọn `thu4` thay vì tiếp tục tăng độ phân giải.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 44.2 | 60.4 | 28.1 | 50.0 | 71.0 | 75.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.5 | 40.2 | 28.7 | 26.5 | 85.4 | 97.3 |
| thu4 | 90+200+0 | 400 | 480 | 10 | 62.8 | 70.7 | 54.9 | 57.6 | 73.8 | 99.8 |
| thu6 | 90+200+0 | 800 | 640 | 5 | 60.9 | 69.0 | 52.8 | 59.1 | 78.0 | 99.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 55.1 | 71.2 | 39.0 | 56.8 | 75.8 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.7 | 67.7 | 39.7 | 52.3 | 73.4 | 99.8 |
| thu5 | 90+200+200 | 600 | 480 | 10 | 53.1 | 68.0 | 38.3 | 54.5 | 79.1 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.5 | 64.5 | 34.5 | 52.3 | 76.7 | 99.8 |

Tôi chọn `thu4` làm cấu hình cuối. Từ baseline `real_only`, AP50 thật tăng 18.6 điểm (44.2 → 62.8). Tiến bộ lớn nằm ở lớp `person`, từ 28.1 lên 54.9, còn `car` tăng từ 60.4 lên 70.7. Cấu hình kết hợp 200 ảnh synthetic ban ngày, lặp dữ liệu thật ba lần và các phép augmentation đơn giản.

Kết quả được chọn trên cùng tập `test_real` gồm 24 ảnh, trong đó chỉ có 25 box `person`. Vì tập này nhỏ và cùng được dùng để so nhiều cấu hình, số 62.8 AP50 có thể hơi lạc quan; khi đưa sang tập chấm riêng, hiệu quả thực tế có thể thấp hoặc cao hơn. Ngoài ra, kết quả có thể bị ảnh hưởng bởi đặc thù của ảnh thật đã rà nhãn và số lần thử trên cùng một tập đánh giá.
