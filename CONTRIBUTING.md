# Contributing to KiranaVec

Thank you for your interest in contributing to **KiranaVec** and the **KiranaLang** ecosystem! Every contribution — whether a new feature, a bug or logic fix, performance improvement, test case, example, or documentation polish — is warmly welcomed and appreciated.

## Ways You Can Contribute

- **Code & Features**: Implement new similarity metrics, indexing strategies, clustering optimizations, or cross-platform improvements.
- **Bug & Logic Fixes**: Fix edge cases, numerical stability issues, validation gaps, or VM/AOT parity bugs.
- **Documentation & Examples**: Improve guides, add `##` KDoc docstrings (KEP-002), clarify parameters, or contribute runnable KiranaLang examples.
- **Testing & Issue Reports**: Add unit tests in `tests/` or report reproducible issues with minimal snippets.

## Development Workflow

1. **Fork & Clone** the repository and create a descriptive feature or fix branch (`feat/...`, `fix/...`, `docs/...`).
2. **Follow Kirana Standards**:
   - **KEP-001**: 4-space indentation, `snake_case` functions/variables, `PascalCase` classes, modular files (`<= 450` lines), LF line endings.
   - **KEP-002**: Document all public classes, methods, and functions with `##` KDoc (`@param`, `@returns`, `@raises`, `@example`).
3. **Run Tests, Linter & Size Checks** before opening a Pull Request:
   ```bash
   kirana test
   kiranalint --kdoc --strict src
   pwsh ./tools/check_src_sizes.ps1
   ```
4. **Open a Pull Request** with a clear summary of what changed, why, and how it was tested.

---

- **Author**: Ravikirana Byadarahalli
- **Sponsored by**: **[RV Anveshana](https://rvanveshana.com)** ([https://rvanveshana.com](https://rvanveshana.com))
- **License**: All contributions are licensed under the MIT License.
