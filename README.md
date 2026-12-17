# RealPLKSR Anime x4 — tự huấn luyện để vượt Real-ESRGAN anime 6B

Mô hình upscale x4 cho ảnh anime/ảnh AI, kiến trúc **RealPLKSR** (partial large-kernel + SLKA), huấn luyện hoàn toàn bằng GitHub Actions, tự nối đợt cho đến khi **vượt trội** `RealESRGAN_x4plus_anime_6B`, rồi tự xuất ONNX.

## 4 workflow chính + 1 workflow test điện thoại
| # | Workflow | Việc làm |
|---|---|---|
| 1 | **Setup** | Tải dataset anime chất lượng cao (Hugging Face), lọc mờ/trùng, cắt crop 512², đẩy lên Release `data`; khởi tạo model (small/medium/large) |
| 2 | **Automatic Training** | Nhập **30–320 phút**. Huấn luyện đúng thời gian đó → lấy **50 ảnh val** làm xấu → upscale → so với Real-ESRGAN anime → báo cáo (Summary + artifact). Chưa vượt thì **tự tạo workflow mới** huấn luyện tiếp; đạt thì dừng và gọi workflow 4 |
| 3 | **Test Model** | Upscale 1 ảnh (đường dẫn trong `test_images/` hoặc URL), kèm so sánh với Real-ESRGAN và Bicubic |
| 5 | **Mobile Benchmark** | Đo tham số, GMACs, dung lượng ONNX, độ trễ 1/N luồng, **tốc độ so với Real-ESRGAN 6B**, RAM kích hoạt và **tile gợi ý** cho điện thoại. Chạy với `source=random` để chọn size TRƯỚC khi train |
| 4 | **Export ONNX** | Xuất ONNX (kích thước động, opset 17), kiểm tra khớp PyTorch, đăng lên Release `onnx`. Chạy tay bất kỳ lúc nào để xuất sớm |

## Cách dùng
1. Tạo repo, đẩy toàn bộ thư mục này lên. **Settings → Actions → General → Workflow permissions: Read and write.**
2. (Tuỳ chọn) Secret `HF_TOKEN` nếu dataset cần đăng nhập.
3. Chạy **1 · Setup** → **2 · Automatic Training** (để `auto_continue` bật).
4. Theo dõi báo cáo từng đợt ở tab Actions → Summary. Muốn lấy model sớm: chạy **4 · Export ONNX** (`weights=best`).

## Tinh chỉnh cho phần cứng giới hạn (`config/mobile.yml`)
- **Setup** tự đo size đã chọn và **dừng ngay** nếu vượt ngân sách (tham số, GMACs, dung lượng fp16, tốc độ so với baseline). Có 4 size: `tiny` < `small` < `medium` < `large`; mặc định ngân sách chỉ cho `tiny`/`small`.
- **Mỗi đợt train** chạy benchmark và đưa kết quả vào báo cáo; `require_mobile_budget: true` nghĩa là đợt chỉ "đạt" khi vừa vượt chất lượng vừa đạt ngân sách.
- **Export ONNX** kèm bảng hiệu năng.
- Độ trễ tuyệt đối đo trên runner CI chỉ để tham khảo (cảnh báo, không chặn); điều kiện chặn dựa trên tỉ lệ so với baseline vì ổn định hơn. Muốn số thật: chạy file ONNX trên máy điện thoại, dùng tile gợi ý trong báo cáo.

## Chống xung đột PyTorch
`requirements.txt` ghim cứng `torch==2.4.1`, `torchvision==0.19.1`, `numpy==1.26.4`, ... ; `scripts/check_env.py` dừng ngay với thông báo rõ nếu lệch phiên bản. Muốn nâng cấp thì sửa đồng loạt trong `requirements.txt`. Checkpoint chỉ lưu `state_dict` nên đổi phiên bản vẫn nạp được.

## Điều kiện huấn luyện (`config/train.yml`)
Degradation 2 bậc kiểu Real-ESRGAN (blur/resize/noise/JPEG) · loss Charbonnier + **edge Sobel** + **FFT** + **VGG perceptual** + **GAN PatchGAN** (bật từ đợt 3) · LR cosine theo thời gian, giảm dần qua các đợt · EMA · gradient clip · bảo vệ NaN (tự khôi phục snapshot) · lưu checkpoint mỗi 5 phút.

## Điều kiện "vượt trội" (`config/criteria.yml`)
Phải thắng baseline về trung bình **PSNR, SSIM, perceptual, sai số biên, độ sắc** theo biên độ đặt sẵn, **và** thắng ≥60% số ảnh ở 4 chỉ số, **liên tiếp 2 đợt**. Có `max_rounds` (24) để không chạy vô hạn — hết số đợt vẫn xuất ONNX kèm cảnh báo.

## Lưu ý thực tế
- Runner GitHub miễn phí chỉ có **CPU** → dùng `small`. Muốn nhanh hơn nhiều: tạo self-hosted runner có GPU rồi đặt Repository variables `RUNNER_LABEL` (nhãn runner) và `TORCH_INDEX` (vd `https://download.pytorch.org/whl/cu121`).
- Vượt Real-ESRGAN 6B ở **mọi** chỉ số không được đảm bảo, nhất là trên CPU; hãy đọc báo cáo và xuất ONNX sớm nếu thấy đủ tốt.
- Dataset mặc định (`nyanko7/danbooru2023`) là gợi ý — kiểm tra tên/đường dẫn file, giấy phép và nội dung trước khi dùng; có thể đổi trong ô nhập của workflow 1.
- Release `state` giữ checkpoint; Release `data` giữ dataset; Release `onnx` giữ model cuối.
