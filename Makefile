test:        ; python -m unittest discover -s tests
experiments: ; python scripts/run_experiments.py && python scripts/plot_results.py
showcase:    ; python scripts/v3_showcase.py
demo:        ; python -m memsim run -w matmul:n=48,order=ikj,ifetch=1 -s memory.model=dram
dashboard:   ; python -m streamlit run streamlit_app.py
