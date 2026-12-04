@echo off
rem ============================================================
rem  スイングトレード判定：このPCでの毎日の更新
rem  ・通常はGitHub上で自動実行されるので、このファイルは予備です
rem  ・大引け後（15時45分以降。おすすめは19時頃）に実行してください
rem  ・結果は logs\local_update.log に記録されます
rem ============================================================
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
echo ===== %date% %time% 開始 ===== >> logs\local_update.log

echo [1/5] GitHubの最新状態を取り込みます...
git pull --rebase >> logs\local_update.log 2>&1
if errorlevel 1 goto :error

echo [2/5] 株価を取得します（数分かかります）...
python -m src.data --period 2y --tag daily >> logs\local_update.log 2>&1
if errorlevel 1 goto :error

echo [3/5] 企業指標（1株純資産）を更新します（週1回だけ約10分）...
python -m src.yfund >> logs\local_update.log 2>&1
if errorlevel 1 goto :error
python -m src.earnings >> logs\local_update.log 2>&1

echo [4/5] 判定とフォワードテストを更新します...
python -m src.daily >> logs\local_update.log 2>&1
if errorlevel 1 goto :error

echo [5/5] 結果をGitHubへ送信します...
git add docs/data config >> logs\local_update.log 2>&1
git commit -m "local update" >> logs\local_update.log 2>&1
git push >> logs\local_update.log 2>&1
if errorlevel 1 goto :error

echo ===== %date% %time% 完了 ===== >> logs\local_update.log
echo.
echo 完了しました。数分後に公開画面へ反映されます。
goto :end

:error
echo ===== %date% %time% 失敗 ===== >> logs\local_update.log
echo.
echo 途中で失敗しました。logs\local_update.log の末尾を確認するか、Claudeに「毎日の更新が失敗した」と伝えてください。

:end
if "%1"=="" pause