# Thực nghiệm P6.2 chưa đạt ngưỡng

Mỗi bản A đấu Alpha-Beta B bật use_threat_eval và use_pvs, caro 15×15, 1 giây/nước,
100 ván/seed, đổi bên, hai nước mở đầu. Runner chạy với 15 worker. Ngưỡng giữ lại
là thắng ít nhất 58% ở cả seed 2026 và 2029.

| Bản thử | Seed 2026 W/D/L | Seed 2029 W/D/L |
| --- | --- | --- |
| VCT | 52/1/47 | 42/0/58 |
| Kiểm tra thắng bằng list | 46/0/54 | 55/0/45 |
| Trọng số tự đấu | 51/0/49 | 43/0/57 |

Các tùy chọn thử đã được loại khỏi agent. Bản vá lưu mã nguồn và test để tái lập
CSV trong checkout riêng. Áp dụng từng bản vá độc lập ở commit nền tương ứng,
rồi chạy cấu hình bằng python -m experiments.run configs/<file>.yaml --workers 15.
Cấu hình của bản thử cần bản vá tương ứng mới chạy được.

| Bản vá | Commit nền | Cấu hình trong configs/ |
| --- | --- | --- |
| p6_vct.patch | 7e68231 | p6_vct.yaml, p6_vct_confirm.yaml |
| p6_fast_board.patch | 1285999 | p6_fast_board.yaml, p6_fast_board_confirm.yaml |
| p6_weights.patch | ff1eaff | p6_weights.yaml, p6_weights_confirm.yaml |

Lấy YAML và bản vá từ nhánh PR trước khi chuyển checkout về commit nền, vì commit
nền có thể chưa chứa các file này. Đặt PYTHONIOENCODING=utf-8 và MPLBACKEND=Agg.
CSV gốc nằm trong experiments/results/.

VCT kiểm tra mọi ô phòng thủ sau ba hở, gồm cả các nước phản công tạo bốn. Test
kiểm chéo bao phủ toàn bộ nước đáp đầu tiên trên thế hai ba hở, sau đó chọn ngẫu
nhiên nước chặn qua 10 seed. Hàm giữ nguyên bàn và giới hạn ngân sách. Phạm vi test
chưa chứng minh đúng cho mọi thế cờ.

Phương án list cho cùng nước, giá trị và 1.470 nút trên 20 thế ở độ sâu 2. Tốc độ
đo luân phiên hai bản là 2.751 và 3.035 nút/s, tăng khoảng 10,3%. Bản vá khôi phục
python -m experiments.p6_benchmark để đo lại. Đây là một lần đo trên máy hiện tại.

Bản vá trọng số khôi phục python -m experiments.tune_weights. Seed huấn luyện 2026,
6 bước, 24 ván/bước, độ sâu 2. Mỗi bước nhiễu vector bảy trọng số và chuẩn hóa FIVE
về 1.000.000 để cố định thang điểm. FIVE không đổi cách nhận diện thắng thật.
Không bước nào vượt điểm 0,5 nên leo đồi giữ bộ mặc định. Để kiểm chứng ứng viên
mới, lấy bước 0, đầu tiên trong các bước hòa điểm cao nhất, cho hai cấu hình đối đầu.
Cấu hình, CSV và lịch sử huấn luyện nằm trong experiments/results/p6_tuning/.
Seed runner huấn luyện 3026 độc lập với hai seed kiểm chứng.

Các ván dùng ngân sách thời gian chịu ảnh hưởng của tải máy. Lint/pytest từng bản
được chạy trong cùng phiên và có khoảng thời gian trùng với runner. Số liệu mô tả
lần chạy đã thực hiện; cần đo lại trên máy ổn định để ước lượng lợi thế nhỏ.
Không phương án nào đạt ngưỡng giữ lại trong lần kiểm tra này.
