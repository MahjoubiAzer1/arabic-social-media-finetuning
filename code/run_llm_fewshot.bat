@echo off
REM Experiment C: few-shot LLM baseline via Ollama (llama3.2:3b). Run AFTER run_lr_search.bat has finished.
REM Safe to re-run: already classified posts are skipped.
cd /d "%~dp0"
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" || (echo Miniconda not found & pause & exit /b 1)
call conda activate ftstudy || (echo Environment ftstudy missing & pause & exit /b 1)
where ollama >nul 2>&1 || (echo Ollama not found - install it from ollama.com & pause & exit /b 1)
echo === Downloading the model if needed (about 2 GB, one time) ===
ollama pull llama3.2:3b || (echo Could not download the model & pause & exit /b 1)
python fewshot_llm.py --csv modeling_progress.csv --outdir results_llm --model llama3.2:3b
echo.
echo === Finished. Results are in the "results_llm" folder. ===
pause
