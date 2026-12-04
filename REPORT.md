# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (pretrained COCO). Baseline được đánh giá trước khi fine-tune. Các vòng sử dụng cùng weight khởi tạo và cấu hình huấn luyện: 50 epochs, imgsz 640, batch 8, freeze 23, AdamW, lr0 0.001, seed 19; Ultralytics 8.4.215, PyTorch 2.14.1+cu130 trên Colab.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh, 103 box gồm 83 `car`, 8 `truck`, 12 `pedestrian`. SHA-256 bộ test: `af7186434663cd5a198a77c76d2569d32ce3922f1652c1b07e47c0acd7323e6a`. Hash này giống nhau ở cả bốn phase.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** sử dụng lô khởi tạo 20 ảnh trong `selections/round0.txt` từ pool để tạo tập train ban đầu trước khi có model fine-tune. Seed chọn ảnh cụ thể và tiêu chí chọn từng ảnh: N/A (chưa có log khởi tạo để xác minh; seed 19 trong metrics là seed huấn luyện). Round 0 có 53 box: 41 car, 7 truck, 5 pedestrian. Round 1 và Round 2 bổ sung lần lượt 15 ảnh, nâng tổng train lên 35 và 50 ảnh.
- **Quy ước tôi tự thêm khi gán nhãn:** không bổ sung lớp mới; áp dụng quy ước nhất quán cho các ca khó: pickup thông thường thuộc car (ví dụ `d19_060.jpg`), bus và rơ-moóc rời không thuộc taxonomy (ví dụ `d19_093.jpg` và ca nghi rơ-moóc `d19_119.jpg`); chỉ vẽ phần đối tượng nhìn thấy, không gồm bóng, box nằm trong biên ảnh, chiều cao tối thiểu 16 px trên ảnh 480 × 300. Ca van thương mại hoặc xe chở thiết bị chưa rõ loại cần xác nhận trước khi chốt nhãn. Đây là cách áp dụng guideline, không phải taxonomy mới.

**Minh bạch phương pháp:** Test và Round 0 có sử dụng AI hỗ trợ tạo nhãn dự thảo từ ảnh; Round 1 và Round 2 dùng pre-label của model rồi sử dụng AI hỗ trợ rà soát, bổ sung, xóa và chỉnh box trước khi import XML. Vì vậy không thể mô tả Test/Round 0 là hoàn toàn tự gán tay theo yêu cầu bài lab. Checker xác nhận tính hợp lệ kỹ thuật, không chứng minh chất lượng ground truth hay mức độ Human QC độc lập.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.674 | 0.806 | 0.767 | 0.786 | 0.861 | 0.328 | 0.832 |
| round0 | 20 | 0.678 | 0.798 | 0.806 | 0.802 | 0.900 | 0.526 | 0.609 |
| round1 | 35 | 0.713 | 0.802 | 0.864 | 0.832 | 0.906 | 0.493 | 0.740 |
| round2 | 50 | 0.749 | 0.781 | 0.864 | 0.820 | 0.904 | 0.563 | 0.781 |

Nguồn: `results/summary.md` và `results/<phase>/metrics.json`. AP50 đo chất lượng phát hiện từng lớp tại IoU 0,50; mAP50 là trung bình AP50 các lớp có nhãn test.

Model cuối: `models/final.pt`, sao chép từ `results/round2/model.pt`, dung lượng 5.433.157 byte. SHA-256 `9c646062502fba42372e8eba74114ab97dce430c297e511c21d0b25e940593c4`, trùng model_sha256 của Round 2.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 (theo trạng thái import) | 66 / 1 / 4 / 9 / 5 | `d19_060.jpg`: pickup dễ nhầm với truck; các xe nằm sát nhau dễ tạo box chồng. `d19_088.jpg`: pedestrian và xe ở xa, nhỏ hoặc bị che, dễ bỏ sót. |
| round2 | 15/15 (theo trạng thái import) | 46 / 1 / 0 / 11 / 7 | `d19_101.jpg`: vật thể mờ giống thùng rác có thể bị nhận nhầm thành xe. `d19_206.jpg`: phần xe thùng trắng bị che, khó phát hiện đủ phạm vi. |

Nguồn số liệu: `labels/round1.edits.json`, `labels/round2.edits.json` và số ảnh train trong metrics. Số ảnh được import không đồng nghĩa với xác nhận Human QC độc lập. Các ví dụ trên lấy từ ghi chú rà soát pre-label; lý do bất định là giả thuyết dựa trên ảnh, chưa đối chiếu giá trị uncertainty cụ thể trong `scores.csv`.

Round 1 có 76 box pre-label và 80 box sau import; Round 2 có 54 box pre-label và 58 box sau import. Mỗi vòng có 19 thao tác chỉnh sửa (chỉnh + đổi lớp + thêm + xóa), tổng 38 thao tác. Đây là số thao tác theo cách ghép box của checker, không phải thời gian lao động đo được.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 từ 0.673635 lên 0.749350, tăng 7,57 điểm phần trăm (khoảng 11,24% tương đối). F1 tăng từ 0.786070 lên 0.820276; recall từ 0.766990 lên 0.864078, trong khi precision giảm từ 0.806122 xuống 0.780702. TP tăng từ 79 lên 89, FN giảm từ 24 xuống 14, FP tăng từ 19 lên 25. Round 1 có F1 cao nhất (0.831776); Round 2 có mAP50 cao nhất. Từ Round 1 đến Round 2, recall giữ nguyên, FP tăng từ 22 lên 25 nên F1 giảm dù AP50 tăng. AP50 và F1 không đo cùng một khía cạnh: AP50 xét đường precision-recall, F1 ở ngưỡng đánh giá cố định.
- **Lớp cải thiện nhiều nhất và lớp kém nhất:** truck tăng AP50 từ 0.327681 lên 0.562879 (+23,52 điểm phần trăm), cải thiện nhiều nhất nhưng vẫn có AP50 thấp nhất ở Round 2. Car tăng từ 0.860995 lên 0.903959 (+4,30 điểm phần trăm). Pedestrian giảm từ 0.832229 xuống 0.781214 (-5,10 điểm phần trăm), mặc dù phục hồi từ 0.608782 ở Round 0. Giả thuyết: số mẫu truck và pedestrian ít, kích thước nhỏ, che khuất và mất cân bằng lớp; cần kiểm tra thêm dữ liệu mới để xác nhận. Riêng Round 2, truck có 5 TP, 7 FP, 3 FN; pedestrian có 8 TP, 3 FP, 4 FN.
- **Lỗi theo ID ảnh:** N/A đối với ID lỗi trên bộ test của model Round 2 vì chưa có nội dung `results/round2/test_predictions.csv` và `preview.jpg` để đối chiếu từng box. Metrics xác nhận có 14 FN (7 car, 3 truck, 4 pedestrian) và 25 FP (15 car, 7 truck, 3 pedestrian), không phải do không có lỗi. Ví dụ thực tế từ pool, không phải test: `d19_206.jpg` có ca bỏ sót phần xe thùng bị che; `d19_101.jpg` có box bị nghi nhận nhầm vật thể giống thùng rác. Giả thuyết tương ứng là che khuất và hình dạng/độ tương phản gây nhầm lẫn. Cần xác minh hai ID lỗi test thật bằng CSV/preview trước khi nộp nếu có thể.
- **Ảnh model chọn khác gì so với ảnh ở vòng 0:** Round 0 là lô khởi tạo trước khi có model fine-tune. Round 1 và Round 2 lấy ảnh chưa gán từ pool theo cơ chế xếp hạng bất định của pipeline, có nhiều ca cần sửa pre-label như xe bị che, xe sát mép ảnh, pickup/van dễ nhầm lớp và vật thể nền dễ nhận nhầm. Đây là nhận xét từ các ca đã rà soát, chưa có thống kê so sánh phân bố độ khó của hai nhóm. Chưa thực hiện đối chứng random sampling cùng ngân sách nên chưa thể kết luận mức tăng mAP50 là do chiến lược Active Learning tốt hơn chọn ngẫu nhiên.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi:** quy mô nhỏ, các frame cùng đoạn ghi có thể tương quan, số truck (8) và pedestrian (12) ít nên một vài lỗi có thể làm AP50 biến động mạnh. Kết quả chỉ phản ánh bộ test hiện tại; không đủ để suy rộng sang mọi điều kiện giao thông. Ngoài ra nhãn test có AI hỗ trợ, chưa xác minh độc lập và việc xem metrics qua nhiều vòng có thể tạo thiên lệch khi lựa chọn model; hash cố định chỉ xác nhận nhãn test không thay đổi, không chứng minh nhãn đúng. Cần bộ test độc lập, được gán và kiểm tra theo quy định, trước khi kết luận khả năng tổng quát hóa.
- **Vòng dừng và kế hoạch nếu có thêm hai giờ:** dừng sau Round 2 với 50 ảnh train, đủ ba vòng huấn luyện bắt buộc; không huấn luyện Round 3. Chọn checkpoint Round 2 vì đạt mAP50 cao nhất trên bộ test hiện tại. Nếu có thêm thời gian, ưu tiên kiểm tra độc lập nhãn, đối chiếu lỗi FN/FP theo ID trong CSV và preview, xác minh các ca van/rơ-moóc khó, rồi bổ sung ảnh có truck và pedestrian từ pool ở Round 3 và đánh giá bằng cùng cấu hình. Nếu đủ thời gian, chạy đối chứng random sampling cùng số ảnh và seed để kiểm tra hiệu quả chiến lược chọn mẫu. Không sửa bộ test đã khóa để tối ưu điểm; nếu cần kiểm tra nhãn test, thực hiện một đánh giá độc lập được ghi rõ, không thay thế âm thầm kết quả hiện tại.
