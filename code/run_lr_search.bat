@echo off
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
REM Learning-rate search (experiment B): XLM-R and MARBERTv2, lr 1e-5 and 3e-5, up to 6 epochs, seed 13.
REM Safe to re-run: finished folds are skipped.
cd /d "%~dp0"
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" || (echo Miniconda not found & pause & exit /b 1)
call conda activate ftstudy || (echo Environment ftstudy missing & pause & exit /b 1)
set COMMON=--csv modeling_progress.csv --outdir results_lrsearch --seeds 13 --max-epochs 6
python finetune_grouped_cv.py %COMMON% --models xlmr --lr 1e-5 --tag lr1e-5
python finetune_grouped_cv.py %COMMON% --models xlmr --lr 3e-5 --tag lr3e-5
python finetune_grouped_cv.py %COMMON% --models marbertv2 --lr 1e-5 --tag lr1e-5
python finetune_grouped_cv.py %COMMON% --models marbertv2 --lr 3e-5 --tag lr3e-5
echo.
echo === Finished. Results are in the "results_lrsearch" folder. ===
pause
