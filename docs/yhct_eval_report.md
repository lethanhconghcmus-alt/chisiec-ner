# Báo cáo đánh giá NER YHCT theo từng loại thực thể

**Kết luận:** trên 150 câu của test5, DeepSeek V4 Flash đạt F1 strict cao nhất ở ZP (0,64) và ZF (0,52, ngang Qwen), và đứng đầu ở ZB (0,32 với ZB-rộng, 0,35 với ZB-lõi). Độ chính xác (P) cao nhưng recall (R) thấp, nên model bỏ sót khoảng một nửa số thuốc và bài thuốc. ZB thấp ở mọi model, và phần lớn lỗi nằm ở ranh giới span. Mẫu nhỏ nên chênh lệch dưới 0,03 giữa DeepSeek và Qwen chưa đủ để xếp hạng.

## 1. Thiết lập

| Mục | Nội dung |
|---|---|
| Gold | `test5.txt` của wanghaisheng/tcm-entity (chữ giản thể, BIO mức ký tự, chưa rõ giấy phép) |
| Mẫu | 150 câu ngẫu nhiên (seed 42), dài 10 đến 120 chữ, gồm 81 ZP, 57 ZF, 429 ZB-rộng, 348 ZB-lõi |
| Chỉ số | P, R, F1 mức thực thể, micro (gộp mọi câu). Tính bằng `scripts/eval_yhct.py` |
| Strict | Dự đoán đúng khi trùng biên và nhãn với gold |
| Lỏng | Dự đoán đúng khi chồng ít nhất 1 chữ với gold cùng nhãn (không phải chuẩn seqeval) |
| Ánh xạ nhãn | 中药 → ZP, 方剂 → ZF, 病名 và 证候 → ZB. Bỏ 煎服法, 书名, 作者, 症候, và bỏ dự đoán rơi vào span đó |
| ZB-rộng | Mọi 病名 và 证候 |
| ZB-lõi | 病名 và 证候 dài tối đa 4 chữ (xấp xỉ theo độ dài, chưa duyệt tay) |

## 2. Kết quả từng thực thể (150 câu, strict)

| Nhãn | Model | P | R | F1 |
|---|---|---|---|---|
| ZP (81) | DeepSeek V4 Flash | 0,97 | 0,48 | **0,64** |
| | Qwen3.6-27B | 0,97 | 0,47 | 0,63 |
| | GLM-4.7 Flash | 0,59 | 0,41 | 0,48 |
| | TCMNER (Monor) | 0,79 | 0,28 | 0,42 |
| ZF (57) | DeepSeek V4 Flash | 0,81 | 0,39 | **0,52** |
| | Qwen3.6-27B | 0,88 | 0,37 | **0,52** |
| | TCMNER (Monor) | 0,30 | 0,23 | 0,26 |
| | GLM-4.7 Flash | 0,71 | 0,09 | 0,16 |
| ZB-rộng (429) | DeepSeek V4 Flash | 0,42 | 0,26 | **0,32** |
| | Qwen3.6-27B | 0,43 | 0,21 | 0,29 |
| | TCMNER (Monor) | 0,36 | 0,19 | 0,25 |
| | GLM-4.7 Flash | 0,10 | 0,07 | 0,08 |
| ZB-lõi (348) | DeepSeek V4 Flash | 0,42 | 0,30 | **0,35** |
| | Qwen3.6-27B | 0,43 | 0,26 | 0,32 |
| | TCMNER (Monor) | 0,36 | 0,22 | 0,27 |
| | GLM-4.7 Flash | 0,10 | 0,08 | 0,09 |

## 3. Kết quả từng thực thể (150 câu, chấm lỏng)

| Nhãn | Model | P | R | F1 |
|---|---|---|---|---|
| ZP | DeepSeek V4 Flash | 1,00 | 0,49 | **0,66** |
| | Qwen3.6-27B | 1,00 | 0,48 | 0,65 |
| | TCMNER (Monor) | 0,97 | 0,35 | 0,51 |
| | GLM-4.7 Flash | 0,59 | 0,41 | 0,48 |
| ZF | DeepSeek V4 Flash | 0,93 | 0,44 | **0,60** |
| | Qwen3.6-27B | 1,00 | 0,42 | 0,59 |
| | TCMNER (Monor) | 0,50 | 0,39 | 0,44 |
| | GLM-4.7 Flash | 0,86 | 0,11 | 0,19 |
| ZB-rộng | DeepSeek V4 Flash | 0,75 | 0,40 | **0,52** |
| | Qwen3.6-27B | 0,77 | 0,34 | 0,47 |
| | TCMNER (Monor) | 0,69 | 0,36 | 0,47 |
| | GLM-4.7 Flash | 0,52 | 0,24 | 0,33 |
| ZB-lõi | DeepSeek V4 Flash | 0,60 | 0,40 | **0,48** |
| | Qwen3.6-27B | 0,63 | 0,34 | 0,45 |
| | TCMNER (Monor) | 0,60 | 0,36 | 0,45 |
| | GLM-4.7 Flash | 0,34 | 0,22 | 0,27 |

## 4. TCMNER trên toàn bộ test5 (663 câu, strict / lỏng)

TCMNER chạy cục bộ nên chấm được trên toàn bộ tập.

| Nhãn | Gold | P | R | F1 strict | F1 lỏng |
|---|---|---|---|---|---|
| ZP | 399 | 0,78 | 0,46 | 0,58 | 0,69 |
| ZF | 226 | 0,32 | 0,26 | 0,29 | 0,44 |
| ZB-rộng | 2.034 | 0,41 | 0,21 | 0,28 | 0,51 |
| ZB-lõi | 1.645 | 0,40 | 0,23 | 0,29 | 0,49 |

Trên 663 câu, TCMNER cao hơn ở ZP (0,58 so với 0,42 trên mẫu 150). Mẫu 150 câu nhỏ và biến động mạnh, nên số liệu tuyệt đối của bảng 2 và 3 có thể lệch khi mở rộng mẫu.

## 5. Nhận xét

- **ZP, ZF:** P cao (0,81 đến 0,97) và R thấp (0,37 đến 0,48) ở DeepSeek và Qwen. Model gán đúng khi gán, nhưng bỏ sót. Nguyên nhân chưa kiểm tra.
- **ZB:** F1 strict từ 0,25 đến 0,35 (trừ GLM) và F1 lỏng từ 0,45 đến 0,52. Khoảng cách giữa hai chỉ số cho thấy lỗi chủ yếu ở biên. Gold gán 证候 rộng (gồm cả mệnh đề như 发汗过多) và không thống nhất với định nghĩa ZB của prompt.
- **ZB-lõi so với ZB-rộng:** F1 strict của ZB-lõi cao hơn ZB-rộng 0,02 đến 0,03. Lọc theo độ dài chưa đủ để chọn giữa hai định nghĩa ZB.
- **GLM-4.7 Flash:** ZB strict 0,08, lỏng 0,33. Chênh lệch này cho thấy biên lệch hệ thống. Chưa tìm ra nguyên nhân. Kết quả GLM chưa nên dùng.

## 6. Giới hạn

- Mẫu 150 câu (khoảng 6.200 chữ) cho bốn model. Chênh lệch dưới 0,03 nằm trong sai số.
- Gold có nhiễu (ví dụ 泻白散 bị gán nhãn 作者) và chưa rõ giấy phép.
- ZB-lõi là xấp xỉ theo độ dài, chưa duyệt tay.
- Chưa chấm vote 2/3.
- Lingdan-4B-R1 chạy trên Kaggle quá chậm (25 đến 36 phút mỗi đoạn) nên không đưa vào bảng. Trên hai đoạn Thương hàn luận, so với mốc DeepSeek giao Qwen (không phải gold), F1 của Lingdan là 0,47 và 0,62.
