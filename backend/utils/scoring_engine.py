import json
import datetime

class ScoringEngine:
    def __init__(self):
        self.results = {}
    
    def calculate_total_score(self, evaluation_results):
        """
        Calculate total score from evaluation results
        """
        total_score = 0
        total_max = 0
        
        for qid, result in evaluation_results.items():
            total_score += result['score']
            total_max += result['max_score']
        
        percentage = (total_score / total_max * 100) if total_max > 0 else 0
        
        return {
            'total_score': round(total_score, 2),
            'total_max': total_max,
            'percentage': round(percentage, 2),
            'grade': self.calculate_grade(percentage)
        }
    
    def calculate_grade(self, percentage):
        """
        Calculate grade based on percentage
        """
        if percentage >= 90:
            return 'A'
        elif percentage >= 80:
            return 'B'
        elif percentage >= 70:
            return 'C'
        elif percentage >= 60:
            return 'D'
        else:
            return 'F'
    
    def generate_report(self, student_info, evaluation_results):
        """
        Generate comprehensive evaluation report
        """
        total_scores = self.calculate_total_score(evaluation_results)
        
        report = {
            'student_info': student_info,
            'evaluation_date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'question_wise_results': evaluation_results,
            'summary': total_scores
        }
        
        return report
    
    def save_report(self, report, file_path):
        """
        Save report to JSON file
        """
        try:
            with open(file_path, 'w') as f:
                json.dump(report, f, indent=4)
            return True
        except Exception as e:
            print(f"Error saving report: {str(e)}")
            return False
    
    def export_to_csv(self, report, file_path):
        """
        Export report to CSV format
        """
        try:
            import csv
            
            with open(file_path, 'w', newline='') as csvfile:
                fieldnames = ['Question', 'Score', 'Max Score', 'Similarity', 'Feedback']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                for qid, result in report['question_wise_results'].items():
                    writer.writerow({
                        'Question': qid,
                        'Score': result['score'],
                        'Max Score': result['max_score'],
                        'Similarity': result['similarity'],
                        'Feedback': result['feedback']
                    })
                
                # Add summary
                writer.writerow({})
                writer.writerow({
                    'Question': 'TOTAL',
                    'Score': report['summary']['total_score'],
                    'Max Score': report['summary']['total_max'],
                    'Similarity': '',
                    'Feedback': f"Grade: {report['summary']['grade']}"
                })
            
            return True
        except Exception as e:
            print(f"Error exporting to CSV: {str(e)}")
            return False