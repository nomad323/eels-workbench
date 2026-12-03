请检查当前 Git 仓库的状态，并解决 chore/tests-and-ci 分支合并到 main 分支时产生的 Pull Request merge conflicts。

要求：
1. 从 origin 获取最新的远程分支。
2. 切换至 chore/tests-and-ci 分支，将最新的 origin/main 合并到该分支。
3. 分析所有冲突，理解双方修改的实际目的，不要简单地全部采用某一方。
4. 对于测试命令的冲突，优先保留 main 分支中的测试方案。
5. 保留双方其他兼容的功能修改，避免功能回退。
6. 运行相关测试，确保合并后的代码正常工作。
7. 检查 git diff，确认没有遗留冲突标记。
8. 提交冲突解决结果并 push 到远程 chore/tests-and-ci 分支，以更新现有 PR。

不要直接修改或 push main 分支，不要 force push，不要擅自合并或关闭 PR。最后报告修改内容和测试结果。