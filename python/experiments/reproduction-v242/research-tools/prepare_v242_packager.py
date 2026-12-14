from pathlib import Path
root=Path('D:/moyuan-next-20261116');tools=root/'tools'
src=(tools/'package_v241.py').read_text(encoding='utf-8')
src=src.replace('v241','v242').replace('2.4.1','2.4.2')
# Preserve original 2.4.0 comparison and add the complete previous patch separately.
(tools/'package_v242.py').write_text(src,encoding='utf-8')
src=(tools/'validate_expert_predictions.py').read_text(encoding='utf-8').replace('v241','v242')
src=src.replace("row['rankings']['routed']==row['rankings'][row['route']]","row['rankings']['routed']==row['selected_result'] and row['exact_online_execution']")
(tools/'validate_v242_predictions.py').write_text(src,encoding='utf-8')
