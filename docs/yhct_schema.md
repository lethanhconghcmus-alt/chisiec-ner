# Schema YHCT và ánh xạ sang gold test5

Nhãn của web: ZP (vị thuốc), ZF (phương thuốc), ZB (bệnh, chứng, triệu chứng).

| Gold (wanghaisheng/tcm-entity) | Nhãn web | Ghi chú |
|---|---|---|
| 中药 | ZP | khớp 1-1 |
| 方剂 | ZF | khớp 1-1 |
| 病名, 证候 | ZB | 证候 rất rộng: gồm triệu chứng và cả mệnh đề lâm sàng (发汗过多, 必发谵语) |
| 煎服法, 书名, 作者, 症候 | bỏ | dự đoán rơi vào span này cũng bị bỏ, không tính FP |

ZB báo theo hai định nghĩa:
- **ZB-rộng**: mọi 病名 và 证候 (theo đúng gold).
- **ZB-lõi**: 病名 và 证候 dài tối đa 4 chữ. Xấp xỉ "bệnh, chứng, triệu chứng rõ ràng", loại bớt mệnh đề dài. Đây là xấp xỉ theo độ dài, chưa phải duyệt tay.

Gold có nhiễu (ví dụ 泻白散 bị gán 作者), chưa rõ giấy phép. Chấm bằng `scripts/eval_yhct.py`.
