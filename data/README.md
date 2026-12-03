# data

Builds the English Lumoda dataset.

The Turkish generator (`perakende-veri`, Lumoda v4) is installed from the Turkish
repository at a pinned commit (see `pyproject.toml`); it is never copied here. This
package runs it, then renames tables, columns and category values using
`../glossary/`. Numbers are not touched, and the tests prove it.

```powershell
pip install -e ".[dev]"
```
