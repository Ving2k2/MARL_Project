"""
Script to add detailed commentary/analysis markdown cells 
after each chart section in compare_experiments_v2.ipynb
"""
import json
import os

NOTEBOOK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                              "apm_5da01_tp", "compare_experiments_v2.ipynb")

def make_markdown_cell(lines):
    """Create a notebook markdown cell from a list of lines."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines
    }

# Define commentary for each section by looking for the section heading text
COMMENTARIES = [
    (
        "Score (environment/score)",
        [
            "### 📊 Nhận xét — Biểu đồ Score tổng thể\n",
            "\n",
            "Biểu đồ `environment/score` thể hiện **điểm trung bình của cả hai đội** (blue và red) theo thời gian huấn luyện (số training steps).\n",
            "\n",
            "**Quan sát chính:**\n",
            "- **Exp 1 (Baseline — Sparse + IPPO)** đạt score thấp nhất (~0.85), cho thấy cấu hình cơ bản với sparse reward và IPPO không đủ mạnh để agents học chiến thuật hiệu quả trong 50M steps.\n",
            "- **Các Exp 2–8** đều đạt mức score cao hơn đáng kể (~1.39–1.45), cho thấy bất kỳ sự cải tiến nào (Dense reward, MAPPO, RoleObs, hoặc RolePolicy) đều mang lại lợi ích rõ rệt so với baseline.\n",
            "- **Exp 8 (Full Model)** đạt score cao nhất (~1.44), nghĩa là kết hợp tất cả các thành phần (Dense + MAPPO + RoleObs + RolePolicy) mang lại hiệu suất tốt nhất.\n",
            "- **Exp 6 (Dense + RolePolicy)** đạt score gần bằng Exp 8 (~1.44), gợi ý rằng RolePolicy architecture có đóng góp quan trọng.\n",
            "\n",
            "**Lưu ý quan trọng:** Score ở đây được wandb tính là `(blue_score + red_score) / 2`, tức là trung bình điểm hai đội, KHÔNG phải tổng điểm. Vì blue team luôn chiếm ưu thế áp đảo so với red team (xem biểu đồ tiếp theo), score thực chất phản ánh chủ yếu hiệu suất của blue team.\n"
        ]
    ),
    (
        "Blue Score",
        [
            "### 📊 Nhận xét — Biểu đồ Blue Score\n",
            "\n",
            "Biểu đồ `environment/blue_score` thể hiện **điểm của đội Blue (team 0)** — tức số lần blue agents capture flag thành công.\n",
            "\n",
            "**Quan sát chính:**\n",
            "- **Blue score luôn rất cao** so với red score ở tất cả các thí nghiệm (dao động 1.7–2.88). Đây là dấu hiệu của **sự mất cân bằng (asymmetry)** trong môi trường CTF: blue team được bố trí ở vị trí có lợi hơn (phía trên bản đồ, gần flag hơn).\n",
            "- **Baseline (Exp 1)** có blue score ~1.70, thấp nhất trong tất cả. Điều này cho thấy sparse reward khiến agents khó học chiến thuật tấn công hiệu quả.\n",
            "- **Exp 8 (Full Model)** đạt blue score cao nhất (~2.88), cho thấy sự kết hợp đầy đủ các cải tiến giúp blue agents tấn công hiệu quả nhất.\n",
            "- **Khoảng cách giữa các Exp 2–8 không quá lớn** (2.76–2.88), gợi ý rằng sau khi vượt qua ngưỡng baseline, các cải tiến có hiệu quả tương đương nhau đối với blue team.\n",
            "\n",
            "**Giải thích sự bất cân bằng Blue >> Red:** Trong môi trường pyquaticus CTF, bản đồ và vị trí khởi tạo không hoàn toàn đối xứng. Blue team (team 0) thường được đặt ở phía có advantage về khoảng cách đến flag của đối thủ. Điều này khiến blue agents dễ capture flag hơn, tạo ra sự chênh lệch lớn giữa blue_score và red_score.\n"
        ]
    ),
    (
        "Red Score",
        [
            "### 📊 Nhận xét — Biểu đồ Red Score\n",
            "\n",
            "Biểu đồ `environment/red_score` thể hiện **điểm của đội Red (team 1)** — tức số lần red agents capture flag thành công.\n",
            "\n",
            "**Quan sát chính:**\n",
            "- **Red score cực kỳ thấp** ở tất cả các thí nghiệm (dao động 0.006–0.021). Điều này xác nhận **sự mất cân bằng nghiêm trọng** giữa hai đội trong môi trường CTF.\n",
            "- Red team gần như không thể capture được flag của blue team, bất kể cấu hình thí nghiệm nào.\n",
            "- **Exp 3 (Dense + IPPO)** có red score cao nhất (~0.021), nhưng con số này vẫn quá nhỏ và không có ý nghĩa thống kê đáng kể.\n",
            "\n",
            "**Nguyên nhân:** Do cơ chế tính điểm trong C code của môi trường (`ctf.h`), `score = (blue_score + red_score) / 2`. Vì red team có vị trí bất lợi về mặt bản đồ (khoảng cách đến flag đối phương xa hơn), nên trong suốt quá trình huấn luyện, red agents gần như không thể hoàn thành nhiệm vụ capture flag.\n",
            "\n",
            "**Tại sao wandb tách riêng 2 loại biểu đồ mà không cho tổng score?**\n",
            "- WandB log từng metric riêng biệt (`blue_score`, `red_score`, `score`) dựa trên cách PufferLib/environment code ghi log.\n",
            "- Biểu đồ `score` ở Section 2 chính là metric tổng hợp (trung bình hai đội).\n",
            "- Việc tách riêng giúp chúng ta **nhận diện được vấn đề asymmetry** mà nếu chỉ nhìn score tổng sẽ bị che khuất.\n"
        ]
    ),
    (
        "Episode Return",
        [
            "### 📊 Nhận xét — Biểu đồ Episode Return\n",
            "\n",
            "Biểu đồ `environment/episode_return` thể hiện **tổng reward trung bình mà agents nhận được trong mỗi episode**.\n",
            "\n",
            "**Quan sát chính:**\n",
            "- **Exp 1 (Baseline)** có episode return thấp nhất (~2.53), phù hợp với việc sparse reward chỉ cung cấp tín hiệu thưa thớt cho agents.\n",
            "- **Exp 8 (Full Model)** đạt episode return cao nhất (~3.66), xác nhận rằng kết hợp tất cả cải tiến mang lại hiệu suất tối ưu.\n",
            "- **Exp 6 (Dense + RolePolicy)** đứng thứ 2 (~3.63), cho thấy kiến trúc RolePolicy có tác dụng mạnh trong việc tối ưu hóa reward thu được.\n",
            "- **Xu hướng chung:** Tất cả các thí nghiệm với dense reward (Exp 3–8) đều có episode return cao hơn đáng kể so với sparse reward (Exp 1–2), cho thấy dense reward giúp agent học nhanh và hiệu quả hơn.\n",
            "\n",
            "**Mối liên hệ với Score:** Episode return và score có tương quan thuận mạnh — thí nghiệm nào có score cao thì episode return cũng cao, xác nhận rằng hàm reward đã được thiết kế phù hợp để hướng agents đến mục tiêu capture flag.\n"
        ]
    ),
    (
        "Entropy",
        [
            "### 📊 Nhận xét — Biểu đồ Entropy\n",
            "\n",
            "Biểu đồ `losses/entropy` thể hiện **mức độ \"ngẫu nhiên\" trong quyết định của policy** — entropy cao nghĩa là policy đang khám phá (exploration) nhiều, entropy thấp nghĩa là policy đã hội tụ và quyết đoán (exploitation).\n",
            "\n",
            "**Quan sát chính:**\n",
            "- **Exp 1 (Baseline)** có entropy cao nhất (~2.55), cho thấy policy chưa hội tụ tốt — agents vẫn đang \"đoán mò\" khá nhiều.\n",
            "- **Exp 6 (Dense + RolePolicy)** có entropy thấp nhất (~2.32), nghĩa là policy đã hội tụ mạnh nhất.\n",
            "- **Xu hướng chung:** Entropy giảm dần khi thêm nhiều cải tiến, cho thấy agents học được chính sách rõ ràng hơn.\n",
            "\n",
            "**Ý nghĩa:** Entropy quá thấp có thể dẫn đến overfitting, nhưng trong trường hợp này, entropy thấp đi kèm với score cao, cho thấy agents đang học đúng hướng.\n"
        ]
    ),
    (
        "Explained Variance",
        [
            "### 📊 Nhận xét — Biểu đồ Explained Variance\n",
            "\n",
            "Biểu đồ `losses/explained_variance` đo lường **chất lượng ước lượng value function** — giá trị 1.0 = hoàn hảo, 0.0 = random.\n",
            "\n",
            "**Quan sát chính:**\n",
            "- **Exp 1 (Baseline)** có explained variance thấp nhất (~0.75). Value function của baseline (sparse reward + IPPO) khó ước lượng do reward quá thưa.\n",
            "- **Tất cả Exp 2–8** đều đạt explained variance rất cao (~0.95–0.97), cho thấy dense reward giúp value function ước lượng chính xác hơn.\n",
            "- **Exp 8 (Full Model)** đạt giá trị cao nhất (~0.968).\n",
            "\n",
            "**Ý nghĩa:** Explained variance cao = critic network hoạt động tốt → policy gradient chính xác hơn → huấn luyện hiệu quả hơn.\n"
        ]
    ),
    (
        "Performance (SPS)",
        [
            "### 📊 Nhận xét — Biểu đồ Performance (Steps Per Second)\n",
            "\n",
            "Biểu đồ SPS thể hiện **tốc độ huấn luyện** tính bằng steps/second.\n",
            "\n",
            "**Quan sát chính:**\n",
            "- Tất cả các thí nghiệm đều có SPS tương đương (~140K–170K steps/sec) vì chạy trên cùng phần cứng.\n",
            "- SPS phản ánh hiệu suất phần cứng, không liên quan đến chất lượng policy.\n",
            "- Sự tương đương SPS đảm bảo so sánh công bằng giữa các thí nghiệm.\n"
        ]
    ),
    (
        "tổng hợp kết quả cuối",
        [
            "### 📊 Nhận xét — Bảng tổng hợp kết quả cuối cùng\n",
            "\n",
            "| Thí nghiệm | Final Score | Nhận xét |\n",
            "|---|---|---|\n",
            "| Exp 1 (Baseline) | 0.85 | Score thấp nhất, entropy cao → policy chưa hội tụ |\n",
            "| Exp 2 (MAPPO) | 1.40 | MAPPO cải thiện +64% so với IPPO |\n",
            "| Exp 3 (Dense) | 1.42 | Dense reward cải thiện +66% |\n",
            "| Exp 4 (Dense+MAPPO) | 1.40 | Kết hợp không tốt hơn từng cái riêng |\n",
            "| Exp 5 (Dense+RoleObs) | 1.40 | RoleObs không thêm nhiều lợi ích |\n",
            "| **Exp 6 (Dense+RolePolicy)** | **1.44** | **RolePolicy tạo khác biệt rõ rệt** |\n",
            "| Exp 7 (Dense+MAPPO+RoleObs) | 1.39 | 3 yếu tố nhưng không tốt bằng Exp 6 |\n",
            "| **Exp 8 (Full Model)** | **1.44** | **Score cao nhất — full model tốt nhất** |\n",
            "\n",
            "**Kết luận chính:**\n",
            "1. **Dense reward** là yếu tố quan trọng nhất (từ 0.85 lên ~1.4).\n",
            "2. **RolePolicy** tạo ra sự khác biệt lớn nhất trong các cải tiến bổ sung.\n",
            "3. **MAPPO** hiệu quả khi dùng đơn lẻ nhưng ít giá trị khi kết hợp dense reward.\n",
            "4. **Sự mất cân bằng Blue >> Red** tồn tại ở TẤT CẢ thí nghiệm — đặc tính của environment.\n"
        ]
    ),
    (
        "Ablation Study",
        [
            "### 📊 Nhận xét — Ablation Study\n",
            "\n",
            "**1 vs 2:** MAPPO cải thiện score +64% — centralized critic hiệu quả ngay cả với sparse reward.\n",
            "\n",
            "**1 vs 3:** Dense reward cải thiện +66% — yếu tố quan trọng nhất.\n",
            "\n",
            "**3 vs 4:** MAPPO + Dense (1.40) < Dense alone (1.42) — MAPPO không thêm giá trị khi đã có dense reward.\n",
            "\n",
            "**3 vs 5:** RoleObs không tạo khác biệt rõ so với Dense alone.\n",
            "\n",
            "**5 vs 6:** RolePolicy +3% so với RoleObs — kiến trúc tách policy theo vai trò hiệu quả hơn.\n",
            "\n",
            "**5 vs 7:** MAPPO không thêm giá trị khi đã có dense + role obs.\n",
            "\n",
            "**6 vs 8:** Full Model ≈ Dense+RolePolicy — MAPPO không thêm đáng kể khi đã có RolePolicy.\n",
            "\n",
            "**1 vs 8:** Full Model cải thiện +69% so với Baseline.\n",
            "\n",
            "---\n",
            "\n",
            "### 🔑 Kết luận tổng thể:\n",
            "1. **Dense reward** có tác động lớn nhất (từ ~0.85 lên ~1.4).\n",
            "2. **RolePolicy** là cải tiến bổ sung hiệu quả nhất.\n",
            "3. **MAPPO** hiệu quả khi dùng đơn lẻ nhưng bị giảm giá trị khi kết hợp dense reward.\n",
            "4. **Role Observation** cần kết hợp RolePolicy mới tạo khác biệt.\n",
            "5. Sự mất cân bằng Blue >> Red là đặc tính bẩm sinh của environment, cần điều chỉnh map/reward để cân bằng.\n"
        ]
    ),
]


def find_section_cell_index(cells, search_text):
    """Find the index of the markdown cell that contains the search text as a section heading."""
    for i, cell in enumerate(cells):
        if cell.get("cell_type") == "markdown":
            source = "".join(cell.get("source", []))
            if search_text in source:
                return i
    return -1


def find_insert_position(cells, section_heading_idx):
    """
    Find the position to insert commentary after the chart code cell.
    """
    for i in range(section_heading_idx + 1, len(cells)):
        if cells[i].get("cell_type") == "code":
            return i + 1
    return section_heading_idx + 1


def main():
    print(f"Reading notebook from: {NOTEBOOK_PATH}")
    
    with open(NOTEBOOK_PATH, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    cells = nb['cells']
    print(f"Total cells before: {len(cells)}")
    
    insertions = []
    
    for search_text, commentary_lines in COMMENTARIES:
        heading_idx = find_section_cell_index(cells, search_text)
        if heading_idx == -1:
            print(f"WARNING: Could not find section: '{search_text}'")
            continue
        
        insert_idx = find_insert_position(cells, heading_idx)
        insertions.append((insert_idx, commentary_lines))
        print(f"Found '{search_text}' at cell {heading_idx}, insert at {insert_idx}")
    
    # Sort by insert index in reverse to avoid offset issues
    insertions.sort(key=lambda x: x[0], reverse=True)
    
    for insert_idx, commentary_lines in insertions:
        new_cell = make_markdown_cell(commentary_lines)
        cells.insert(insert_idx, new_cell)
        print(f"Inserted commentary at position {insert_idx}")
    
    with open(NOTEBOOK_PATH, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    
    print(f"\nDone! Total commentary cells added: {len(insertions)}")
    print(f"Total cells after: {len(nb['cells'])}")


if __name__ == "__main__":
    main()
