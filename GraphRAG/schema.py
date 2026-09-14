"""Schema Knowledge Graph Đông y dùng chung cho tất cả module truy vấn."""

KG_SCHEMA = """
=== CẤU TRÚC KNOWLEDGE GRAPH - DONGYI ===

NODES & PROPERTIES:
1. CÂY_THUỐC:
   Properties: tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng,
               công_dụng, liều_dùng, nơi_sống_thu_hái,
               thành_phần_hóa_học, đơn_thuốc
2. TÊN_KHÁC:
   Properties: tên
3. HỌ_THỰC_VẬT:
   Properties: tên_họ
4. BỘ_PHẬN_DÙNG:
   Properties: tên_bộ_phận
5. BỆNH:
   Properties: tên_bệnh, mô_tả, mã_bệnh
6. TRIỆU_CHỨNG:
   Properties: mô_tả
7. BÀI_THUỐC:
   Properties: tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý, ghi_chú,
               đối_tượng_phù_hợp, lưu_ý, công_dụng_khác
   (KHÔNG có property nguyên_liệu — phải dùng relationship CHỨA_NGUYÊN_LIỆU)
8. NGUYÊN_LIỆU:
   Properties: tên_nguyên_liệu
9. CÔNG_HIỆU:
   Properties: tên_công_hiệu
10. CÔNG_DỤNG:
   Properties: mô_tả

RELATIONSHIPS:
- (CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC)
- (CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT)
- (CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(BỘ_PHẬN_DÙNG)
- (CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(CÔNG_DỤNG)
- (BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:CẢI_THIỆN_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
- (BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU {liều_lượng}]->(NGUYÊN_LIỆU)
- (BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)

QUY TẮC BẮT BUỘC:
- Luôn dùng toLower() khi so sánh chuỗi.
- Dùng c.thành_phần_hóa_học, c.tên_khoa_học, c.tính_vị_tác_dụng, c.công_dụng, c.liều_dùng, c.mô_tả (là PROPERTY, không phải relationship).
- Dùng bt.liều_lượng_cách_dùng (không phải bt.liều_dùng), t.mô_tả (không phải t.tên), cd.mô_tả (không phải cd.tên_công_dụng), ch.tên_công_hiệu (không phải ch.mô_tả).
- Chỉ sinh câu lệnh ĐỌC (MATCH / OPTIONAL MATCH / WITH / WHERE / RETURN / ORDER BY / LIMIT). Không bao giờ dùng CREATE, MERGE, DELETE, SET, REMOVE, DROP.
"""
