# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), dùng chung cho mọi vòng so sánh. Cấu hình: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, lấy từ ba đoạn ghi R04, R05, R06, mỗi đoạn 10 ảnh. Có 3 ảnh không có vật nào đạt tiêu chí. Tổng 99 box: `car` 83, `truck` 6, `pedestrian` 10. Bộ test lệch hẳn về `car`, nên AP50 của `truck` và `pedestrian` sẽ dao động mạnh, vì mỗi box đúng hoặc sai làm thay đổi nhiều điểm.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng `al.py init --seed 42` và giữ nguyên danh sách gợi ý. Công cụ chia pool theo đoạn ghi, rồi lần lượt lấy ảnh từ từng đoạn, bỏ qua ảnh cách ảnh đã chọn dưới 3 giây trong cùng đoạn. Kết quả trải đủ 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh. Lý do giữ nguyên:
  - Vòng 0 chưa có model để đo độ bất định, nên ưu tiên độ phủ: mỗi đoạn ghi (góc quay, ánh sáng, mật độ xe khác nhau) đều có ảnh trong tập train.
  - Ràng buộc 3 giây tránh chọn các khung gần như trùng nhau, phí công gán.
  - Pool không cân bằng: R01, R03, R07, R08 có 60 ảnh mỗi đoạn, còn R02, R09, R10 chỉ có 6. Chia đều theo đoạn nên các đoạn ngắn được lấy nhiều hơn tỉ lệ của chúng, giúp model không chỉ học bối cảnh của bốn đoạn dài.
  - Pool (R01–R03, R07–R10) và test (R04–R06) không chung đoạn ghi nào, nên kết quả test đo khả năng tổng quát sang đoạn ghi mới.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Không có

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model    | Ảnh train | mAP50 | Precision | Recall |    F1 | AP50 car | AP50 truck | AP50 pedestrian |
| -------- | ---------: | ----: | --------: | -----: | ----: | -------: | ---------: | --------------: |
| baseline |          0 | 0.638 |     0.796 |  0.788 | 0.792 |    0.864 |      0.222 |           0.828 |
| round0   |         20 | 0.794 |     0.857 |  0.848 | 0.853 |    0.917 |      0.683 |           0.781 |
| round1   |         35 | 0.709 |     0.828 |  0.828 | 0.828 |    0.926 |      0.479 |           0.723 |
| round2   |         50 | 0.700 |     0.833 |  0.808 | 0.821 |    0.910 |      0.448 |           0.743 |

Mọi vòng đều train lại từ `yolo26n.pt` với cùng cấu hình và đo trên cùng bộ test đã chốt (`test_sha256` giống nhau ở cả bốn phase). Kết quả tốt nhất là round0. Thêm 30 ảnh do model chọn ở round1 và round2 làm mAP50 giảm từ 0.794 xuống 0.709 rồi 0.700, nhưng vẫn cao hơn baseline 0.062.

Số TP / FP / FN theo lớp (ngưỡng tin cậy 0,25, lấy từ `metrics.json`):

| Model    | car (83 box) | truck (6 box) | pedestrian (10 box) |
| -------- | ------------ | ------------- | ------------------- |
| baseline | 67 / 8 / 16  | 4 / 11 / 2    | 7 / 1 / 3           |
| round0   | 72 / 5 / 11  | 4 / 7 / 2     | 8 / 2 / 2           |
| round1   | 72 / 7 / 11  | 3 / 4 / 3     | 7 / 6 / 3           |
| round2   | 70 / 8 / 13  | 3 / 5 / 3     | 7 / 3 / 3           |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng  | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân                                                                                                                                                                                                                                                                            |
| ------ | --------------------------------------------: | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| round1 |                                       15 / 15 | 45 / 14 / 1 / 9 / 7                               | `d19_217` (độ bất định 0.94, đoạn R03, 9 box tin cậy ≥ 0,05). Cảnh ngược sáng lúc hoàng hôn, độ tương phản thấp. Có một dãy xe nhỏ ở xa hai bên đường, nhiều chiếc đỗ sát nhau, nên model cho nhiều box có độ tin cậy quanh 0,5. Sau khi soát còn 6 box `car`.                          |
| round2 |                                       15 / 15 | 34 / 6 / 2 / 7 / 4                                | `d19_086` (độ bất định 0.92, đoạn R03, 9 box tin cậy ≥ 0,05). Cùng kiểu cảnh ngược sáng của R03. Dãy xe đỗ chồng nhau ở lề trái, một xe thân cao màu trắng nằm giữa ranh giới `car` / `truck`, và người nhỏ đứng ngược sáng bên phải. Sau khi soát còn 5 `car` và 1 `pedestrian`. |

Cả hai vòng đều duyệt đủ danh sách model chọn. Vòng 2 có 2 ảnh không có vật đạt tiêu chí, tôi đánh dấu **Đã duyệt** với 0 box. Model đã chọn tiếp 15 ảnh cho round3 (`selections/round3.txt`), nhưng tôi không gán vòng này.

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** Model cuối (round2) đạt mAP50 0.700, cao hơn baseline 0.638. Theo lớp:

  - `car`: 0.864 → 0.910. Số bỏ sót giảm từ 16 xuống 13.
  - `truck`: 0.222 → 0.448. Số nhận nhầm giảm từ 11 xuống 5.
  - `pedestrian`: 0.828 → 0.743. Đây là lớp duy nhất giảm.

  Phần lớn mức tăng đến từ việc sửa ranh giới `car` / `truck`. Lớp `truck` của COCO gồm cả pickup và xe thân cao, còn hướng dẫn của bài xếp pickup, SUV và van chở người vào `car`. Baseline gọi nhiều xe con cỡ lớn là `truck` với box gần như trùng nhãn (IoU ≥ 0,94), ví dụ `d19_049`, `d19_084`, `d19_184`, `d19_220`, `d19_280`. Mỗi lỗi như vậy tính một FP `truck` và một FN `car`. Ở round2, các xe này đã được nhận đúng là `car`.
- **Lớp cải thiện nhiều nhất và lớp kém nhất**

  - **Cải thiện nhiều nhất là `truck`.** So với baseline, round2 tăng 0.226, còn round0 tăng tới 0.461. Lý do: nhãn của tôi dạy lại cho model quy ước `car` / `truck` khác với COCO.
  - **`truck` vẫn có AP thấp nhất (0.448).** Tập train chỉ có 17 box `truck` trên 50 ảnh, còn test chỉ có 6 box, nên đúng hay sai một box là AP đổi khoảng 0,1–0,2. Từ round0 sang round1, TP `truck` giảm từ 4 xuống 3, và chừng đó đủ làm AP rơi từ 0.683 xuống 0.479.
  - **`pedestrian` là lớp duy nhất kém hơn baseline.** TP giữ nguyên 7, nhưng FP tăng từ 1 lên 3 (round1 lên tới 6). Giả thuyết: COCO đã có detector người rất tốt. Với `freeze=23`, chỉ đầu phát hiện được train lại, và tập train chỉ có 17 box `pedestrian`, nên model mất một phần độ hiệu chỉnh của COCO thay vì học thêm.
- **Lỗi theo ID ảnh** (round2, đối chiếu `test_predictions.csv` với `labels/test.xml`, khớp cùng lớp ở IoU ≥ 0,5)

  - **Bỏ sót: `d19_266`.** Model bỏ sót 3 vật:

    - SUV đang mở cốp, box 67×59 px;
    - xe phía sau nó, box 27×32 px;
    - người đang cúi vào cốp xe, box 19×43 px.

    Hai người đứng cạnh thì được phát hiện. Giả thuyết: người và vali che phần lớn xe, cốp mở làm đổi hình dạng xe, và box người chồng lên box xe nên NMS có thể đã gộp mất. Tập train ít cảnh người và xe chồng nhau kiểu này. Ngoài ra còn một kiểu bỏ sót lặp lại: 5/13 FN `car` cao chỉ 16–21 px (`d19_035`, `d19_042`, `d19_123`, `d19_145`, `d19_280`), sát ngưỡng gán nhãn 16 px.
  - **Nhận nhầm: `d19_024`.** Model cho `car` (0.65) trên chiếc van trắng ở lề trái mà tôi gán `truck`. IoU giữa hai box là 0.88, nên đây là sai lớp chứ không sai vị trí, và nó tính một FP `car` cộng một FN `truck`. Giả thuyết: van chỉ 43×29 px, không thấy rõ có kính dọc thân hay không. Hướng dẫn ghi "không rõ → `car`", nên chính nhãn test của ca này cũng có thể gây tranh cãi. Thêm nữa, model chỉ học từ 17 box `truck`.
  - **Nhận nhầm do nhãn test thiếu: `d19_214`.** Model cho `car` (0.90) ở mép phải (x 450–480). Xem lại ảnh thì đó là một xe tối màu bị cắt ở mép, vẫn nhận ra được. Theo hướng dẫn, xe này phải được gán. Như vậy FP này là lỗi của nhãn test, không phải của model. Tôi không sửa test sau khi xem kết quả, đúng quy tắc, và ghi nhận lỗi này ở mục Giới hạn.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**

  - **Độ phủ đoạn ghi.** Vòng 0 tôi chọn đều 7 đoạn ghi (2–3 ảnh mỗi đoạn), trung bình 2,4 box/ảnh, có 2 ảnh trống. Model tập trung vào R03, R07, R08: 10/15 ảnh ở round1 và 10/15 ở round2. Round2 không có ảnh nào từ R02 hay R10.
  - **Loại cảnh.** Model chọn cảnh đông xe hơn: 4,6 box/ảnh ở round1 và 3,3 ở round2. Ảnh bất định nhất là cảnh R03 ngược sáng, có dãy xe nhỏ đỗ sát nhau.
  - **Phân bố lớp.** Box mới chủ yếu là `car`: 54/69 ở round1 và 41/49 ở round2. Lớp hiếm được thêm rất ít: `truck` 5 + 5 box, `pedestrian` 10 + 3 box.

  Điểm bất định trung bình 3 box không ưu tiên lớp hiếm, nên active learning tốn công gán thêm nhiều `car` khó mà không bù được `truck` và `pedestrian`. Đây là giả thuyết chính cho việc mAP50 giảm sau round0. Giả thuyết phụ: các vòng sau học thêm nhiều cảnh R03/R07/R08, khác các đoạn R04–R06 của test.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - **Lớp hiếm có quá ít mẫu.** Test chỉ có 6 box `truck` và 10 box `pedestrian`. Một box đúng hay sai làm AP50 của các lớp này đổi khoảng 0,1–0,2, nên mức giảm 0.794 → 0.700 nằm trong khoảng nhiễu có thể có. Tôi không kết luận được round0 thực sự tốt hơn round2.
  - **Mỗi phase chỉ train một lần** với một seed, nên tôi chưa đo được độ dao động giữa các lần train.
  - **Ba đoạn ghi R04–R06** chỉ đại diện cho một số kiểu đường và ánh sáng. Kết quả không suy rộng được cho cảnh đêm, mưa hay đường cao tốc.
  - **Bộ test có lỗi nhãn** (`d19_214` thiếu một xe ở mép, `d19_024` van có thể gán sai lớp). Tôi giữ nguyên bộ test đã chốt để các vòng so sánh công bằng, nhưng điều này làm precision của `car` và AP của `truck` thấp hơn thực tế một chút.
  - **AP50 chỉ xét IoU 0,5**, nên chưa phản ánh độ sát của box với vật nhỏ.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau round2 vì hết thời gian của buổi lab, và vòng 3 không cộng điểm. Model cuối nộp là round2 (`models/final.pt`).
  - Nếu có thêm hai giờ, tôi sẽ làm các việc sau:
    1. Train lại round0 và round2 với 3 seed khác nhau để biết mức giảm mAP có vượt nhiễu không.
    2. Lập một baseline chọn ngẫu nhiên 50 ảnh với cùng ngân sách gán nhãn, để kiểm tra active learning có thực sự tốt hơn chọn ngẫu nhiên.
    3. Sửa cách chọn ảnh, kết hợp độ bất định với ưu tiên ảnh có `truck` / `pedestrian` và trải đều đoạn ghi, rồi chạy round3.
    4. Soát lại tính nhất quán của nhãn van/pickup giữa các vòng.
