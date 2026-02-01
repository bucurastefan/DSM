import zipfile
import os

def create_zip():
    # Naming convention based on M2: "Report Title_Name1_Name2.zip"
    # Title from M3_Report.tex: "M3 Report: Enhanced Architecture and Domain Robustness"
    # Names: Bucura Stefan-Alexandru
    
    zip_name = "M3 Report Enhanced Architecture and Domain Robustness_Bucura_Stefan_Alexandru.zip"
    
    files_to_include = [
        "M3 Report Enhanced Architecture and Domain Robustness.pdf",
        "src",
        "results_mixed"
    ]
    
    print(f"Creating {zip_name}...")
    
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for item in files_to_include:
            if os.path.isfile(item):
                zipf.write(item)
                print(f"  Added file: {item}")
            elif os.path.isdir(item):
                for root, dirs, files in os.walk(item):
                    for file in files:
                        file_path = os.path.join(root, file)
                        # Keep relative path in zip
                        arcname = os.path.relpath(file_path, os.getcwd())
                        zipf.write(file_path, arcname)
                        print(f"  Added file: {arcname}")
            else:
                print(f"  Warning: {item} not found!")
                
    print("Done!")

if __name__ == "__main__":
    create_zip()
