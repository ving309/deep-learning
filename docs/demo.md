# Hướng dẫn Demo mô hình Fashion-MNIST

## 1. Mục đích
Tài liệu hướng dẫn chạy chức năng Demo phân loại ảnh thời trang bằng mô hình CNN trên PyTorch. Mô hình dự đoán ảnh đầu vào thuộc một trong 10 lớp Fashion-MNIST: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag và Ankle boot.

| Nhãn | Lớp |
|---:|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## 2. Chuẩn bị trước khi chạy
Cần có mã nguồn dự án, các thư viện Python mà dự án sử dụng (đặc biệt là PyTorch, NumPy và Matplotlib), Notebook `03_evaluation_and_inference.ipynb` và checkpoint `models/best_model.pth`. Nếu chưa có checkpoint, hãy chạy Notebook huấn luyện để tạo file trọng số trước.

## 3. Mở Notebook Demo
Mở dự án bằng Jupyter Notebook hoặc JupyterLab, sau đó mở `03_evaluation_and_inference.ipynb`. Chạy lần lượt các ô lệnh cần thiết từ trên xuống dưới để nạp thư viện, cấu hình, kiến trúc mô hình và trọng số.

**Lưu ý:** Demo hiện được triển khai trong Notebook thông qua hàm `predict_single()`. Dự án không có giao diện Demo độc lập trong file `demo.py`.

## 4. Nạp mô hình đã huấn luyện
Notebook cần khởi tạo đúng kiến trúc CNN và nạp trọng số tương ứng từ `models/best_model.pth`. Đường dẫn được tính từ thư mục gốc dự án. Nếu checkpoint chưa tồn tại hoặc đường dẫn không chính xác, quá trình nạp mô hình sẽ thất bại.

## 5. Chuẩn bị ảnh đầu vào
Hàm `predict_single()` nhận dữ liệu ảnh dưới dạng mảng số, không tự động đọc ảnh từ đường dẫn file. Ảnh cần là grayscale, kích thước 28 × 28 pixel, với dạng `28 × 28` hoặc `1 × 28 × 28`.

Pixel ảnh gốc thường nằm trong khoảng 0–255. Với dữ liệu này, cần chia cho 255 để đưa về khoảng 0–1 trước khi gọi hàm với `already_normalized=False`.

## 6. Dự đoán bằng `predict_single()`
Hàm áp dụng chuẩn hóa theo Mean = `0.2860` và Standard Deviation = `0.3530`.

- `already_normalized=False`: hàm thực hiện chuẩn hóa mean/std bên trong. Ảnh đầu vào cần ở khoảng 0–1.
- `already_normalized=True`: dữ liệu được xem là đã chuẩn hóa mean/std; hàm không chuẩn hóa lại.

Ví dụ với ảnh đã đưa về khoảng 0–1:

```python
prediction = predict_single(
    image,
    already_normalized=False
)
```

Trong đó `image` là ảnh grayscale có kích thước 28 × 28 hoặc 1 × 28 × 28.

## 7. Ví dụ lấy ảnh từ tập kiểm tra
Có thể sử dụng một ảnh trong `test_dataset` để minh họa:

```python
image, label = test_dataset[0]

prediction = predict_single(
    image,
    already_normalized=True
)
```

Chỉ dùng cách gọi trên khi `test_dataset` đã áp dụng pipeline tiền xử lý và `image` đã được chuẩn hóa. Nếu ảnh vẫn là pixel thô 0–255, hãy chia cho 255 và sử dụng `already_normalized=False`. Tên biến và kiểu kết quả cần đối chiếu với phần định nghĩa trong Notebook.

## 8. Định dạng đầu vào và lưu ý

| Thuộc tính | Yêu cầu |
|---|---|
| Loại ảnh | Grayscale |
| Kích thước | 28 × 28 pixel |
| Dạng dữ liệu | `28 × 28` hoặc `1 × 28 × 28` |
| Pixel thô | 0–255; chia 255 trước khi chuẩn hóa |
| Pixel trong khoảng 0–1 | `already_normalized=False` |
| Đã chuẩn hóa mean/std | `already_normalized=True` |

- Không truyền trực tiếp ảnh RGB ba kênh nếu chưa chuyển sang grayscale.
- Hàm không tự đọc ảnh từ file, thay đổi kích thước hoặc chuyển RGB sang grayscale.
- Tránh chuẩn hóa lặp lại dữ liệu.
- Ảnh nên được tiền xử lý tương thích với dữ liệu Fashion-MNIST dùng khi huấn luyện.

## 9. Đọc kết quả dự đoán
Kết quả cho biết lớp mà mô hình dự đoán phù hợp nhất với ảnh đầu vào. Đối chiếu nhãn dự đoán với bảng 10 lớp ở Mục 1 để xác định tên sản phẩm. Nếu Notebook hiển thị xác suất hoặc điểm số của từng lớp, giá trị cao hơn thể hiện lớp được mô hình ưu tiên hơn trong lần dự đoán đó. Dự đoán của mô hình không bảo đảm luôn chính xác.

## 10. Quy trình Demo
1. Mở `03_evaluation_and_inference.ipynb`.
2. Chạy các ô lệnh nạp thư viện và cấu hình.
3. Khởi tạo mô hình và nạp `models/best_model.pth`.
4. Chuẩn bị ảnh grayscale 28 × 28.
5. Đưa ảnh về đúng khoảng giá trị và trạng thái chuẩn hóa.
6. Gọi `predict_single()`.
7. Quan sát nhãn dự đoán và kết quả Notebook trả về.

## 11. Kết quả đầu ra
Demo cho phép kiểm tra khả năng phân loại một ảnh đầu vào thành một trong 10 lớp Fashion-MNIST. Để đánh giá chất lượng mô hình trên toàn bộ tập kiểm tra, cần xem Accuracy, Precision, Recall, F1-score và ma trận nhầm lẫn trong phần đánh giá của Notebook. Một lần dự đoán đơn lẻ chỉ minh họa chức năng suy luận, không thay thế việc đánh giá trên tập kiểm tra.
