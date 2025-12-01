import json
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

class AblationAnalyzer:
    """
    Phân tích kết quả ablation study từ file đã chạy
    """
    
    def __init__(self, results_dir="experiments/ablation_results"):
        self.results_dir = results_dir
        self.df = None
        self.analysis = None
    
    def load_results(self):
        """Load kết quả từ file CSV hoặc JSON"""
        csv_file = os.path.join(self.results_dir, 'ablation_results_detail.csv')
        json_file = os.path.join(self.results_dir, 'ablation_results_detail.json')
        
        if os.path.exists(csv_file):
            print(f"Đang load từ {csv_file}")
            self.df = pd.read_csv(csv_file, encoding='utf-8-sig')
            print(f"Đã load {len(self.df)} dòng dữ liệu")
            return True
        elif os.path.exists(json_file):
            print(f"Đang load từ {json_file}")
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.df = pd.DataFrame(data)
            print(f"Đã load {len(self.df)} dòng dữ liệu")
            return True
        else:
            print(f"Không tìm thấy file kết quả trong {self.results_dir}")
            return False
    
    def calculate_metrics(self):
        """Tính các metrics chi tiết"""
        if self.df is None:
            print("Chưa load dữ liệu! Gọi load_results() trước.")
            return None
        
        print("\n" + "="*70)
        print("TÍNH TOÁN METRICS")
        print("="*70)
        
        # 1. Metrics cơ bản
        analysis = self.df.groupby('config').agg({
            'kg_results_count': ['mean', 'sum', 'std'],
            'answer': lambda x: x.str.len().mean(),
            'cypher_generated': lambda x: x.notna().sum(),
            'is_correct': 'sum'
        }).round(2)
        
        analysis.columns = [
            'Avg_KG_Results', 'Total_KG_Results', 'Std_KG_Results',
            'Avg_Answer_Length', 'Cypher_Success_Count', 'Correct_Answers'
        ]
        
        # 2. Accuracy (%)
        total_questions = self.df.groupby('config').size()
        analysis['Total_Questions'] = total_questions
        analysis['Accuracy_%'] = (analysis['Correct_Answers'] / total_questions * 100).round(2)
        
        # 3. Success rate (có KG results)
        success_count = self.df[self.df['kg_results_count'] > 0].groupby('config').size()
        analysis['KG_Retrieval_Success_%'] = (success_count / total_questions * 100).fillna(0).round(2)
        
        # 4. Cypher generation success rate
        analysis['Cypher_Gen_Success_%'] = (
            analysis['Cypher_Success_Count'] / analysis['Total_Questions'] * 100
        ).round(2)
        
        self.analysis = analysis
        
        print("\nMETRICS TỔNG QUAN:")
        print(analysis)
        
        return analysis
    
    def compare_configs(self):
        """So sánh chi tiết giữa các config"""
        if self.analysis is None:
            print("Chưa tính metrics! Gọi calculate_metrics() trước.")
            return
        
        print("\n" + "="*70)
        print("SO SÁNH GIỮA CÁC CẤU HÌNH")
        print("="*70)
        
        # Lấy baseline (Full_GraphRAG)
        if 'Full_GraphRAG' in self.analysis.index:
            baseline = self.analysis.loc['Full_GraphRAG']
            baseline_acc = baseline['Accuracy_%']
            
            print(f"\nBaseline (Full_GraphRAG): {baseline_acc:.2f}% accuracy")
            print("\nĐộ giảm so với baseline:")
            
            for config in self.analysis.index:
                if config != 'Full_GraphRAG':
                    config_acc = self.analysis.loc[config, 'Accuracy_%']
                    diff = baseline_acc - config_acc
                    print(f"  {config:20s}: -{diff:6.2f}% (còn {config_acc:.2f}%)")
    
    def analyze_failure_cases(self):
        """Phân tích các trường hợp fail"""
        if self.df is None:
            return
        
        print("\n" + "="*70)
        print("PHÂN TÍCH TRƯỜNG HỢP THẤT BẠI")
        print("="*70)
        
        for config in self.df['config'].unique():
            config_df = self.df[self.df['config'] == config]
            failed_df = config_df[config_df['is_correct'] == False]
            
            print(f"\n{config}:")
            print(f"  Tổng số fail: {len(failed_df)}/{len(config_df)}")
            
            # Nguyên nhân fail
            no_kg_results = failed_df[failed_df['kg_results_count'] == 0]
            has_kg_but_wrong = failed_df[failed_df['kg_results_count'] > 0]
            
            print(f"  - Không tìm được KG results: {len(no_kg_results)}")
            print(f"  - Có KG nhưng sai: {len(has_kg_but_wrong)}")
            
            # Ví dụ fail
            if len(failed_df) > 0:
                print(f"\n  Ví dụ câu hỏi fail:")
                for idx, row in failed_df.head(3).iterrows():
                    print(f"    - Q: {row['question']}")
                    print(f"      GT: {row['ground_truth']}")
                    print(f"      KG results: {row['kg_results_count']}")
    
    def plot_comparison(self):
        """Vẽ biểu đồ so sánh"""
        if self.analysis is None:
            return
        
        print("\n" + "="*70)
        print("TẠO BIỂU ĐỒ SO SÁNH")
        print("="*70)
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Accuracy comparison
        ax1 = axes[0, 0]
        self.analysis['Accuracy_%'].sort_values().plot(
            kind='barh', ax=ax1, color='skyblue'
        )
        ax1.set_xlabel('Accuracy (%)')
        ax1.set_title('Accuracy Comparison')
        ax1.grid(True, alpha=0.3)
        
        # 2. KG Results count
        ax2 = axes[0, 1]
        self.analysis['Avg_KG_Results'].sort_values().plot(
            kind='barh', ax=ax2, color='lightgreen'
        )
        ax2.set_xlabel('Average KG Results')
        ax2.set_title('KG Retrieval Performance')
        ax2.grid(True, alpha=0.3)
        
        # 3. Success rates
        ax3 = axes[1, 0]
        success_df = self.analysis[['Accuracy_%', 'KG_Retrieval_Success_%']]
        success_df.plot(kind='bar', ax=ax3)
        ax3.set_ylabel('Percentage (%)')
        ax3.set_title('Success Rates Comparison')
        ax3.legend(['Accuracy', 'KG Retrieval Success'])
        ax3.grid(True, alpha=0.3)
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 4. Answer length distribution
        ax4 = axes[1, 1]
        for config in self.df['config'].unique():
            config_df = self.df[self.df['config'] == config]
            answer_lengths = config_df['answer'].str.len()
            ax4.hist(answer_lengths, alpha=0.5, label=config, bins=20)
        ax4.set_xlabel('Answer Length (characters)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Answer Length Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Lưu biểu đồ
        plot_file = os.path.join(self.results_dir, 'ablation_comparison.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"\nĐã lưu biểu đồ: {plot_file}")
        
        plt.show()
    
    def export_summary(self):
        """Xuất báo cáo tóm tắt"""
        if self.analysis is None:
            return
        
        # Lưu metrics summary
        summary_file = os.path.join(self.results_dir, 'ablation_summary.csv')
        self.analysis.to_csv(summary_file, encoding='utf-8-sig')
        print(f"\nĐã lưu summary: {summary_file}")
        
        # Tạo báo cáo text
        report_file = os.path.join(self.results_dir, 'ablation_report.txt')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("ABLATION STUDY REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write("METRICS SUMMARY:\n")
            f.write(str(self.analysis) + "\n\n")
            
            # Ranking
            f.write("RANKING BY ACCURACY:\n")
            ranked = self.analysis.sort_values('Accuracy_%', ascending=False)
            for idx, (config, row) in enumerate(ranked.iterrows(), 1):
                f.write(f"{idx}. {config:20s}: {row['Accuracy_%']:6.2f}%\n")
            
            # Impact analysis
            if 'Full_GraphRAG' in self.analysis.index:
                baseline_acc = self.analysis.loc['Full_GraphRAG', 'Accuracy_%']
                f.write("\n\nIMPACT OF ABLATIONS:\n")
                for config in self.analysis.index:
                    if config != 'Full_GraphRAG':
                        config_acc = self.analysis.loc[config, 'Accuracy_%']
                        impact = baseline_acc - config_acc
                        f.write(f"{config:20s}: -{impact:6.2f}%\n")
        
        print(f"Đã lưu report: {report_file}")
    
    def run_full_analysis(self):
        """Chạy toàn bộ phân tích"""
        if not self.load_results():
            return
        
        self.calculate_metrics()
        self.compare_configs()
        self.analyze_failure_cases()
        self.plot_comparison()
        self.export_summary()
        
        print("\n" + "="*70)
        print("HOÀN THÀNH PHÂN TÍCH!")
        print("="*70)

if __name__ == "__main__":
    # Chỉ định thư mục chứa kết quả
    results_dir = os.path.join(
        os.path.dirname(__file__), 
        'experiments/ablation_results'
    )
    
    analyzer = AblationAnalyzer(results_dir)
    
    # Chạy phân tích đầy đủ
    analyzer.run_full_analysis()
    
    # Hoặc chạy từng bước riêng lẻ:
    # analyzer.load_results()
    # analyzer.calculate_metrics()
    # analyzer.compare_configs()
    # analyzer.analyze_failure_cases()
    # analyzer.plot_comparison()
    # analyzer.export_summary()