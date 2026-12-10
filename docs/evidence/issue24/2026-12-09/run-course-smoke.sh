set -euo pipefail
for attempt in $(seq 1 120); do
 if grep -q '^COMPLETE ' /home/jovyan/m2-validation-final/issue22-final-workflow.log; then break; fi
 sleep 5
done
grep -q '^COMPLETE ' /home/jovyan/m2-validation-final/issue22-final-workflow.log
date -u '+START %Y-%m-%dT%H:%M:%SZ'
.venv/bin/python -m scripts.prepare_course_run --model qwen2.5-vl-3b --split dev --n 2 --attack pgd --eps 8 --steps 20 --selected-settings configs/selected_defense_settings_2026-12-09.json --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --processor-revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --output configs/course-pgd8-smoke.yaml
.venv/bin/python scripts/run_experiment.py --config configs/course-pgd8-smoke.yaml --output-dir artifacts/issue24/course-pgd8-smoke/run --warmup 0 > course-qwen-smoke.log 2>&1
.venv/bin/python scripts/run_experiment.py --config configs/course-pgd8-smoke.yaml --output-dir artifacts/issue24/course-pgd8-smoke/run --warmup 0 > course-qwen-resume.log 2>&1
.venv/bin/python -m scripts.prepare_course_run --model llava-1.5-7b-4bit --split dev --n 2 --attack none --eps 0 --steps 0 --selected-settings configs/selected_defense_settings_2026-12-09.json --revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9 --processor-revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9 --output configs/course-llava-clean-smoke.yaml
.venv/bin/python scripts/run_experiment.py --config configs/course-llava-clean-smoke.yaml --output-dir artifacts/issue24/course-llava-clean-smoke/run --warmup 0 > course-llava-smoke.log 2>&1
.venv/bin/python scripts/run_experiment.py --config configs/course-llava-clean-smoke.yaml --output-dir artifacts/issue24/course-llava-clean-smoke/run --warmup 0 > course-llava-resume.log 2>&1
date -u '+COMPLETE %Y-%m-%dT%H:%M:%SZ'
