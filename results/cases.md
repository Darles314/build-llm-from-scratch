# Bảng 6 — Error analysis (14 ca)

Nhãn do heuristic ĐO ĐƯỢC (src/eval/cases.py); người viết báo cáo phải đọc lại từng ca trước khi kết luận.

| # | nguon | loai | length | depth | prompt | dai_bang | model_tra_loi | nhan |
|---|---|---|---|---|---|---|---|---|
| 1 | base512_interp | không truy xuất được | 512 | 0.1 | ctx=494 tok · needle vị trí 2 | two three four zero one four | A A S S S S S S S S S S | chưa học hành vi truy xuất |
| 2 | base512_interp | không truy xuất được | 512 | 0.1 | ctx=501 tok · needle vị trí 2 | four eight nine zero seven eight | " " " " " was a " different " and " | chưa học hành vi truy xuất |
| 3 | base512_interp | không truy xuất được | 512 | 0.1 | ctx=499 tok · needle vị trí 2 | five four two eight six eight | " " " " " " " and " " " " | chưa học hành vi truy xuất |
| 4 | longctx-linear | không truy xuất được | 512 | 0.1 | ctx=494 tok · needle vị trí 2 | two three four zero one four | "It is a secret of the zoo where you can find | chưa học hành vi truy xuất |
| 5 | longctx-linear | không truy xuất được | 512 | 0.1 | ctx=501 tok · needle vị trí 2 | four eight nine zero seven eight | "The magic word is that the magic word is a magic | chưa học hành vi truy xuất |
| 6 | longctx-linear | không truy xuất được | 512 | 0.1 | ctx=499 tok · needle vị trí 2 | five four two eight six eight | "It means you can get hurt or lost or hurt." Lily | chưa học hành vi truy xuất |
| 7 | longctx-linear | mẫu ĐÚNG nhưng lặp vô hạn sau đáp án | 512 | 0.1 | ctx=494 tok · needle vị trí 2 | two three four zero one four | two three four zero one four. four. four zero one | lặp-ảo giác ('four') |
| 8 | needle_cpu | mẫu ĐÚNG nhưng lặp vô hạn sau đáp án | 512 | 0.1 | ctx=494 tok · needle vị trí 2 | two three four zero one four | two three four zero one four. four. four zero one | lặp-ảo giác ('four') |
| 9 | needle_pure | mẫu ĐÚNG nhưng lặp vô hạn sau đáp án | 512 | 0.1 | ctx=494 tok · needle vị trí 2 | two three four zero one four | two three four zero one four. four. four. four one | lặp-ảo giác ('four') |
| 10 | needle_pure | mẫu ĐÚNG nhưng lặp vô hạn sau đáp án | 512 | 0.1 | ctx=501 tok · needle vị trí 2 | four eight nine zero seven eight | four eight nine zero seven eight.eight. eight. eight zero | lặp-ảo giác ('eight') |
| 11 | needle_pure | mẫu ĐÚNG nhưng lặp vô hạn sau đáp án | 512 | 0.1 | ctx=499 tok · needle vị trí 2 | five four two eight six eight | five four two eight six eight. eight. eight. four eight | lặp-ảo giác ('eight') |
| 12 | tokenizer | '123456' mã hóa thành 7 token | None | None | '123456' | (nén tốt = 1-2 token) | 7 token: [' ', '1', '2', '3', '4', '5', '6'] | BPE 8k cắt số/URL |
| 13 | tokenizer | '3.14159' mã hóa thành 8 token | None | None | '3.14159' | (nén tốt = 1-2 token) | 8 token: [' ', '3', '.', '1', '4', '1', '5', '9'] | BPE 8k cắt số/URL |
| 14 | tokenizer | 'https://example.com/a_1' mã hóa thành 15 token | None | None | 'https://example.com/a_1' | (nén tốt = 1-2 token) | 15 token: [' ', 'ht', 't', 'ps', ':', '/', '/', 'exam'] | BPE 8k cắt số/URL |

## Đếm theo nhãn

{"chưa học hành vi truy xuất": 6, "lặp-ảo giác": 5, "BPE 8k cắt số/URL": 3}