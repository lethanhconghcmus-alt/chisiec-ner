# Báo cáo đánh giá NER YHCT theo từng loại thực thể (bản sửa lỗi)

**Bản này thay thế bản trước.** Bản trước chấm sai: script chỉ lấy thực thể của câu đầu tiên trong mỗi mẫu, vì pipeline tách câu ở 。！？； dù chọn "giữ nguyên". 414 trong 663 câu gold có dấu kết câu ở giữa, nên recall bị tính thấp hơn thực tế rất nhiều. Đã sửa cách cộng offset và chạy lại toàn bộ. Mọi số trong bản trước đều không dùng được.

**Kết luận:** trên 150 câu của test5, Qwen3.6-27B và DeepSeek V4 Flash ngang nhau ở ZP (F1 strict 0,83 và 0,81). DeepSeek hơn ở ZF (0,73 so với 0,70) và ZB (0,41 so với 0,35). Vote 2/3 không vượt DeepSeek riêng. ZB là nhãn yếu nhất ở mọi model (F1 strict 0,11 đến 0,41), và F1 lỏng cao hơn nhiều (0,46 đến 0,71), nên lỗi chủ yếu ở ranh giới.

## 1. Thiết lập

| Mục | Nội dung |
|---|---|
| Gold | `test5.txt` của wanghaisheng/tcm-entity (chữ giản thể, BIO mức ký tự, chưa rõ giấy phép) |
| Mẫu | 150 câu ngẫu nhiên (seed 42), dài 10 đến 120 chữ: 81 ZP, 57 ZF, 429 ZB-rộng, 348 ZB-lõi |
| Chỉ số | P, R, F1 mức thực thể, micro. Tính bằng `scripts/eval_yhct.py` |
| Strict | Đúng khi trùng biên và nhãn |
| Lỏng | Đúng khi chồng ít nhất 1 chữ với gold cùng nhãn (không phải chuẩn seqeval) |
| Ánh xạ nhãn | 中药 → ZP, 方剂 → ZF, 病名 và 证候 → ZB. Bỏ 煎服法, 书名, 作者, 症候, và bỏ dự đoán rơi vào span đó |
| ZB-rộng | Mọi 病名 và 证候 |
| ZB-lõi | 病名 và 证候 dài tối đa 4 chữ (xấp xỉ theo độ dài, chưa duyệt tay) |

## 2. Strict, 150 câu

| Nhãn | Model | P | R | F1 |
|---|---|---|---|---|
| ZP (81) | Qwen3.6-27B | 0,92 | 0,75 | **0,83** |
| | DeepSeek V4 Flash | 0,85 | 0,77 | 0,81 |
| | Vote 2/3 (DeepSeek, Qwen, GLM) | 0,86 | 0,75 | 0,80 |
| | TCMNER (Monor) | 0,76 | 0,43 | 0,55 |
| | GLM-4.7 Flash | 0,52 | 0,57 | 0,54 |
| ZF (57) | DeepSeek V4 Flash | 0,72 | 0,74 | **0,73** |
| | Qwen3.6-27B | 0,78 | 0,63 | 0,70 |
| | Vote 2/3 | 0,78 | 0,56 | 0,65 |
| | TCMNER (Monor) | 0,40 | 0,44 | 0,42 |
| | GLM-4.7 Flash | 0,75 | 0,16 | 0,26 |
| ZB-rộng (429) | DeepSeek V4 Flash | 0,40 | 0,41 | **0,41** |
| | TCMNER (Monor) | 0,39 | 0,31 | 0,35 |
| | Qwen3.6-27B | 0,38 | 0,32 | 0,35 |
| | Vote 2/3 | 0,39 | 0,29 | 0,34 |
| | GLM-4.7 Flash | 0,10 | 0,12 | 0,11 |
| ZB-lõi (348) | DeepSeek V4 Flash | 0,40 | 0,48 | **0,43** |
| | Qwen3.6-27B | 0,37 | 0,37 | 0,37 |
| | Vote 2/3 | 0,39 | 0,34 | 0,37 |
| | TCMNER (Monor) | 0,38 | 0,33 | 0,36 |
| | GLM-4.7 Flash | 0,10 | 0,15 | 0,12 |

## 3. Chấm lỏng (F1), 150 câu

| Nhãn | DeepSeek | Qwen | Vote 2/3 | TCMNER | GLM |
|---|---|---|---|---|---|
| ZP | 0,82 | **0,84** | 0,82 | 0,63 | 0,56 |
| ZF | **0,89** | 0,82 | 0,76 | 0,65 | 0,29 |
| ZB-rộng | **0,71** | 0,65 | 0,60 | 0,61 | 0,46 |
| ZB-lõi | **0,64** | 0,58 | 0,55 | 0,58 | 0,36 |

## 4. TCMNER trên toàn bộ test5 (663 câu)

TCMNER chạy cục bộ nên chấm được trên toàn bộ tập.

| Nhãn | Gold | P | R | F1 strict | F1 lỏng |
|---|---|---|---|---|---|
| ZP | 399 | 0,78 | 0,55 | 0,65 | 0,75 |
| ZF | 226 | 0,39 | 0,41 | 0,40 | 0,60 |
| ZB-rộng | 2.034 | 0,41 | 0,34 | 0,37 | 0,67 |
| ZB-lõi | 1.645 | 0,40 | 0,37 | 0,38 | 0,62 |

## 5. Nhận xét

- **ZP, ZF:** DeepSeek và Qwen đạt F1 strict 0,70 đến 0,83, P và R cân bằng. Chênh lệch giữa hai model nhỏ hơn sai số của mẫu 150 câu.
- **ZB:** F1 strict 0,35 đến 0,41, F1 lỏng 0,58 đến 0,71. Khoảng cách này cho thấy lỗi nằm ở ranh giới. Định nghĩa ZB trong gold (证候 rộng, gồm cả mệnh đề lâm sàng) khác định nghĩa trong prompt.
- **ZB-lõi so với ZB-rộng:** chênh lệch nhỏ (DeepSeek 0,43 so với 0,41), nên lọc theo độ dài chưa đủ để chọn giữa hai định nghĩa.
- **Vote 2/3 không vượt DeepSeek riêng** ở ZF và ZB, vì lấy phần chung của các model làm recall giảm.
- **GLM-4.7 Flash:** ZB strict 0,11 nhưng lỏng 0,46, biên lệch hệ thống. Chưa tìm ra nguyên nhân.
- **TCMNER** kém hơn các LLM ở ZP và ZF nhưng ngang ở ZB.

## 6. Giới hạn

- Mẫu 150 câu (khoảng 6.200 chữ). Chênh lệch dưới 0,05 giữa các model nằm trong sai số.
- Gold có nhiễu (ví dụ 泻白散 bị gán 作者) và chưa rõ giấy phép. Gold chủ yếu lấy từ 温病条辨, 医宗金鉴, 金匮要略, nên là văn lý luận và phương thuốc.
- ZB-lõi là xấp xỉ theo độ dài, chưa duyệt tay.
- Lingdan-4B-R1 chạy trên Kaggle quá chậm (25 đến 36 phút mỗi đoạn), không đưa vào bảng.
