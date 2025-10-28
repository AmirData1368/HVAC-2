# API Reference

This folder contains comprehensive documentation for all public APIs, functions, and components.

Currently, no source files defining public APIs were detected in the repository. As you add code, please add corresponding documentation files using the templates below.

## How to document a new API

Create a new markdown file under `docs/api/` that mirrors the module or component path. Use the following section structure:

- Title: `<Module or Component Name>`
- Summary: One-sentence high-level purpose
- Import/Setup: How to import or initialize
- Public API: Methods/props/options with types and default values
- Usage Examples: Minimal, common, and advanced use cases
- Notes & Caveats: Edge cases, performance notes, security considerations
- Changelog: Significant changes affecting users

## Templates

### Module/Library Template

```md
# <ModuleName>

**Summary**: <One sentence>

## Installation
```bash
# if published as a package
npm install <package-name>
# or
pip install <package-name>
```
```

## Import/Setup
```ts
import { <ExportedSymbol> } from '<package-name>';
```

## Public API

### `<functionName>(param: Type): ReturnType`
- **Description**: <what it does>
- **Parameters**:
  - `param` (Type): <description>
- **Returns**: ReturnType — <description>
- **Throws**: <errors>

## Usage Examples

```ts
const result = functionName(input);
```

## Notes & Caveats
- <Important behaviors>

## Changelog
- v1.0.0: Initial release
```

### React Component Template

```md
# <ComponentName>

**Summary**: <One sentence>

## Import
```tsx
import { <ComponentName> } from '<package-name>';
```

## Props
| Name | Type | Default | Required | Description |
|------|------|---------|----------|-------------|
| `propName` | `string` | `""` | No | What it does |

## Usage
```tsx
<<ComponentName> propName="value" />
```

## Accessibility
- Keyboard navigation, ARIA roles, color contrast, etc.

## Notes & Caveats
- <Important behaviors>

## Changelog
- v1.0.0: Initial release
```
