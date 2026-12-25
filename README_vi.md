# ComfyUI-RelayVSR-Plus

*[English](README.md)*

Hai node để upscale video bằng [RelayVSR](https://github.com/kopperx/RelayVSR) trong ComfyUI. Chúng thay cho hai node gốc và có thêm:

- decode nhanh hơn
- chế độ `steady` giúp giảm hiện tượng texture "phập phồng" (pulse)
- thu nhỏ video ngay trong node, đỡ tốn RAM

Không cần thêm model hay thư viện Python nào. Hai node gốc vẫn giữ nguyên.

## Cài

1. Chép thư mục `ComfyUI-RelayVSR-Plus` vào `ComfyUI/custom_nodes`.
2. Khởi động lại ComfyUI. ComfyUI phải đủ mới để có sẵn RelayVSR (đã thử với bản 0.49.0).
3. Tải model ở [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR). Model và VAE phải cùng là x2, hoặc cùng là x4.

## Dùng

**Đã có workflow:** thay hai node này, nối dây y như cũ rồi chạy.

| Node gốc | Node mới |
|---|---|
| RelayVSRConditioning | **RelayVSR Plus Conditioning** |
| VSR Decode | **RelayVSR Plus Decode** |

Phải thay cả hai, không thay lẻ một node. Phần còn lại giữ nguyên (KSampler: 1 step, cfg 1).

**Chưa có workflow:** kéo file [`example_workflows/relayvsr_plus_x2.json`](example_workflows/relayvsr_plus_x2.json) vào ComfyUI rồi chọn video. Workflow này dùng model x2.

## Chọn chế độ nào?

**Hãy bắt đầu với `fast`. Nếu không thấy pulse, hoặc thấy mà không phiền, cứ dùng `fast`.** Chỉ thử `steady` khi pulse làm bạn khó chịu.

### Bản gốc chạy thế nào, và vì sao có pulse

Bản gốc không cho mọi khung hình đi qua model AI lớn, vì như vậy rất chậm. Model lớn chỉ vẽ **1 khung trong mỗi 15 khung**, gọi là *keyframe*. Sau đó một decoder nhỏ và nhẹ dựng các khung ở giữa, lấy chi tiết từ keyframe ở hai bên.

Điểm yếu: model lớn phải *tự nghĩ ra* chi tiết nhỏ (lông, vải, da, tóc), và đến mỗi keyframe nó lại nghĩ ra một lần nữa. Vì vậy hai keyframe không bao giờ có sợi lông hay sợi vải giống hệt nhau. Ở giữa, chi tiết phải đổi dần từ phiên bản này sang phiên bản kia, và khung càng xa keyframe thì chi tiết càng yếu. Mắt sẽ thấy texture lúc nét, lúc mờ, lúc xê dịch, lặp đi lặp lại. Đó là pulse. Nó rõ nhất ở texture nhỏ đang chuyển động.

### `fast` (mặc định)

Cùng cách làm với bản gốc: 15 khung một keyframe, hình rất giống, **pulse như bản gốc**. Chỉ có decode là nhanh hơn.

### `steady`

- **7** khung một keyframe, nên chi tiết ít có thời gian bị lệch đi.
- Bám theo chuyển động trong video và dời chi tiết của keyframe theo, để texture dính vào vật thể.

**Chế độ này chỉ giảm pulse, không xoá hết.** Trong các clip đã thử, pulse yếu đi khoảng một phần ba đến một nửa ở chỗ dễ thấy nhất. Nó cũng không làm video nét hơn.

> ⚠️ **`steady` chậm hơn rõ rệt:** mất khoảng 1,5 lần thời gian của `fast` với model x4, và khoảng 3 lần với model x2.

Khi máy lia nhanh, hoặc có người cử động nhiều trước tường trơn, `fast` thường hợp hơn.

### Tốc độ

KSampler + Decode trên RTX 3090 Ti, đo trong lúc phát triển. Máy của bạn sẽ cho số khác.

| Video | Model | Gốc | `fast` | `steady` |
|---|---|---|---|---|
| 124 khung | x4 | 51 đến 55 giây | 44 giây | 64 giây |
| 243 khung | x4 | 98 giây | 78 giây | 112 giây |
| 240 khung, nguồn 720p | x2 | 22 giây | 16 giây | 42 đến 52 giây |

Dòng x2 lấy từ hai clip tương tự nhau, không phải một clip chạy ba lần.

## Node decode khác gì bản gốc?

- **Nhanh hơn:** ở chế độ `fast`, node chỉ tìm chi tiết ở gần từng điểm thay vì tìm ra xa, nên ít việc hơn.
- **Tự làm theo chế độ:** chỉ cần chọn một lần ở node Conditioning.
- **Đỡ tốn RAM khi thu nhỏ:** từng khung được thu nhỏ trên GPU *trước khi* đưa sang RAM, nên không phải lưu video cỡ lớn. Nếu dùng một node resize riêng, RAM phải chứa cả video cỡ lớn trước đã.
- **VRAM không tăng theo độ dài video**, vì node làm từng khung một. Bản gốc cũng vậy.

Video đã xong vẫn phải nằm vừa trong RAM. 10 giây cỡ 1440x2560 (240 khung) cần khoảng 10,6 GB ở `scale` 1, và khoảng 2,7 GB ở `scale` 0.5. Video rất dài thì nên chia đoạn.

## `scale`

Model luôn phóng to 2 lần hoặc 4 lần. Sau đó `scale` thu nhỏ kết quả lại để đỡ tốn RAM và ổ đĩa.

| `scale` | Model x2 cho ra | Model x4 cho ra |
|---|---|---|
| **1** (mặc định) | 2 lần | 4 lần |
| **0.5** | bằng cỡ nguồn | 2 lần |
| **0.25** | nửa cỡ nguồn | bằng cỡ nguồn |

**Ở mức 1, bước thu nhỏ được bỏ qua hoàn toàn.** Thu nhỏ không làm KSampler nhanh hơn.

## Các mục khác

| Mục | Tác dụng |
|---|---|
| `detail` | Giữ lại bao nhiêu chi tiết được thêm vào. 1 là giữ hết. |
| `method` | Cách thu nhỏ. Cứ để `spline36`. |
| `resize_device` | Nơi thu nhỏ. `cuda` nhanh hơn. |
| `debug_log` | In thời gian và VRAM ra console. |

## Nên biết

- Đây là bản beta, mới thử trên một card NVIDIA (RTX 3090 Ti).
- Model x2 có thể vẽ một vệt sáng hoặc tối mảnh dọc theo đường kẻ trên tường trơn. Lỗi này do model, node gốc cũng bị. Hãy thử model x4 với `scale` 0.5.

## Nguồn và giấy phép

- [RelayVSR](https://github.com/kopperx/RelayVSR) của nhóm tác giả, model x2 của [LightX2V](https://huggingface.co/lightx2v/RelayVSR_X2), phần hỗ trợ trong ComfyUI và file model của [Comfy-Org](https://huggingface.co/Comfy-Org/RelayVSR).
- Một phần code dựa trên code RelayVSR của ComfyUI, nên gói này dùng cùng giấy phép: [GPL-3.0](LICENSE).
