#!/usr/bin/env python3
"""
GLSL to SkSL Converter for LYGIA Shader Library

Converts GLSL shader files to Skia's SkSL format for use with Skia Runtime Effects.

Usage:
    python glsl2sksl.py                    # Convert all GLSL files
    python glsl2sksl.py path/to/file.glsl  # Convert specific file
    python glsl2sksl.py --check            # Verify all .sksl files are up to date
    python glsl2sksl.py --dry-run          # Show what would be converted
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


# Type name mappings from GLSL to SkSL
TYPE_MAPPINGS = [
    # Vector types
    (r'\bvec2\b', 'float2'),
    (r'\bvec3\b', 'float3'),
    (r'\bvec4\b', 'float4'),
    (r'\bivec2\b', 'int2'),
    (r'\bivec3\b', 'int3'),
    (r'\bivec4\b', 'int4'),
    (r'\buvec2\b', 'uint2'),
    (r'\buvec3\b', 'uint3'),
    (r'\buvec4\b', 'uint4'),
    (r'\bbvec2\b', 'bool2'),
    (r'\bbvec3\b', 'bool3'),
    (r'\bbvec4\b', 'bool4'),
    # Matrix types
    (r'\bmat2\b', 'float2x2'),
    (r'\bmat3\b', 'float3x3'),
    (r'\bmat4\b', 'float4x4'),
    (r'\bmat2x2\b', 'float2x2'),
    (r'\bmat2x3\b', 'float2x3'),
    (r'\bmat2x4\b', 'float2x4'),
    (r'\bmat3x2\b', 'float3x2'),
    (r'\bmat3x3\b', 'float3x3'),
    (r'\bmat3x4\b', 'float3x4'),
    (r'\bmat4x2\b', 'float4x2'),
    (r'\bmat4x3\b', 'float4x3'),
    (r'\bmat4x4\b', 'float4x4'),
]

# Precision qualifiers to remove
PRECISION_REMOVALS = [
    (r'\bhighp\s+', ''),
    (r'\bmediump\s+', ''),
    (r'\blowp\s+', ''),
    (r'precision\s+\w+\s+\w+\s*;\s*\n?', ''),
]

# Function/built-in mappings
FUNCTION_MAPPINGS = [
    # Texture sampling - GLSL to SkSL
    (r'\btexture2D\s*\(', 'sample('),
    (r'\btextureCube\s*\(', 'sample('),
    # Note: 'texture(' in GLSL 3.0+ is already close to SkSL's 'sample('
    # but we need to be careful not to break 'texture' in other contexts
    (r'\btexture\s*\(\s*(\w+)\s*,', r'sample(\1,'),
]

# Built-in variable mappings
BUILTIN_MAPPINGS = [
    (r'\bgl_FragCoord\b', 'sk_FragCoord'),
    (r'\bgl_FragColor\b', 'sk_FragColor'),
    (r'\bgl_Position\b', 'sk_Position'),
    (r'\bgl_PointSize\b', 'sk_PointSize'),
    (r'\bgl_VertexID\b', 'sk_VertexID'),
    (r'\bgl_InstanceID\b', 'sk_InstanceID'),
    (r'\bgl_FrontFacing\b', 'sk_Clockwise'),
]

# Preprocessor directives to handle
VERSION_REMOVAL = r'#version\s+\d+(\s+\w+)?\s*\n?'

# Include guard pattern
INCLUDE_GUARD_PATTERN = re.compile(
    r'#ifndef\s+(FNC_\w+|[\w_]+_GLSL)\s*\n'
    r'#define\s+\1\s*\n'
    r'(.*?)'
    r'#endif\s*(?://.*)?$',
    re.DOTALL | re.MULTILINE
)

# Include directive pattern
INCLUDE_PATTERN = re.compile(r'#include\s*[<"]([^>"]+)[>"]')

# Macro definition pattern (simple object-like macros)
DEFINE_PATTERN = re.compile(r'#define\s+(\w+)\s+(.+?)(?=\n|$)')

# Function-like macro pattern
FUNC_MACRO_PATTERN = re.compile(r'#define\s+(\w+)\s*\(([^)]*)\)\s+(.+?)(?=\n|$)')


class GLSLToSkSLConverter:
    """Converts GLSL shader code to SkSL format."""

    def __init__(self, lygia_root: Path, flatten_includes: bool = True):
        self.lygia_root = lygia_root
        self.flatten_includes = flatten_includes
        self.included_files: Set[Path] = set()
        self.defines: Dict[str, str] = {}
        self.func_macros: Dict[str, Tuple[List[str], str]] = {}

    def convert_file(self, glsl_path: Path) -> str:
        """Convert a GLSL file to SkSL."""
        self.included_files = set()
        self.defines = {}
        self.func_macros = {}

        source = glsl_path.read_text()

        # Stage 1: Preprocess (resolve includes, handle macros)
        if self.flatten_includes:
            source = self._resolve_includes(source, glsl_path)

        # Stage 2: Handle preprocessor directives
        source = self._process_preprocessor(source)

        # Stage 3: Transform syntax
        source = self._transform_syntax(source)

        # Stage 4: Clean up
        source = self._cleanup(source)

        return source

    def _resolve_includes(self, source: str, current_file: Path) -> str:
        """Recursively resolve #include directives."""
        lines = source.split('\n')
        result = []

        for line in lines:
            match = INCLUDE_PATTERN.match(line.strip())
            if match:
                include_path = match.group(1)
                resolved_path = self._resolve_include_path(include_path, current_file)

                if resolved_path and resolved_path not in self.included_files:
                    self.included_files.add(resolved_path)
                    try:
                        included_source = resolved_path.read_text()
                        # Recursively resolve includes in the included file
                        included_source = self._resolve_includes(included_source, resolved_path)
                        result.append(f'// Included from: {include_path}')
                        result.append(included_source)
                        result.append(f'// End include: {include_path}')
                    except Exception as e:
                        result.append(f'// Failed to include: {include_path} ({e})')
                else:
                    result.append(f'// Already included or not found: {include_path}')
            else:
                result.append(line)

        return '\n'.join(result)

    def _resolve_include_path(self, include_path: str, current_file: Path) -> Optional[Path]:
        """Resolve an include path to an absolute path."""
        # Try relative to current file
        relative_path = current_file.parent / include_path
        if relative_path.exists():
            return relative_path.resolve()

        # Try relative to lygia root
        root_path = self.lygia_root / include_path
        if root_path.exists():
            return root_path.resolve()

        # Try stripping 'lygia/' prefix if present
        if include_path.startswith('lygia/'):
            stripped = include_path[6:]
            root_path = self.lygia_root / stripped
            if root_path.exists():
                return root_path.resolve()

        return None

    def _process_preprocessor(self, source: str) -> str:
        """Process preprocessor directives."""
        # Remove version directives
        source = re.sub(VERSION_REMOVAL, '', source)

        # Process conditionals line by line for better control
        # This handles FNC_ guards, #ifdef/#else/#endif, and constant definitions
        source = self._process_conditionals_linebyline(source)

        return source

    def _process_conditionals_linebyline(self, source: str) -> str:
        """Process conditional preprocessor directives line by line."""
        lines = source.split('\n')
        result = []
        skip_stack = []  # Stack of booleans: True = skip this block
        guard_stack = []  # Track what type of guard (for matching #endif)

        # Defines to keep (convert to const)
        const_defines = {}

        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Handle #ifndef
            if stripped.startswith('#ifndef '):
                guard_name = stripped[8:].strip()

                # Check if this is a function guard (FNC_*) - track but don't skip
                if guard_name.startswith('FNC_'):
                    guard_stack.append('FNC')
                    i += 1
                    continue

                # Check if this is a constant definition block
                # Could be simple: #ifndef X / #define X value / #endif
                # Or nested: #ifndef X / #ifdef Y / #define X val1 / #else / #define X val2 / #endif / #endif
                const_value = self._extract_const_definition(lines, i, guard_name)
                if const_value is not None:
                    const_defines[guard_name] = const_value
                    # Skip to matching #endif
                    depth = 1
                    i += 1
                    while i < len(lines) and depth > 0:
                        l = lines[i].strip()
                        if l.startswith('#if'):
                            depth += 1
                        elif l.startswith('#endif'):
                            depth -= 1
                        i += 1
                    continue

                # For other #ifndef, don't skip (keep content)
                skip_stack.append(False)
                guard_stack.append('ifndef')
                i += 1
                continue

            # Handle #ifdef - skip these blocks (use default/else behavior)
            elif stripped.startswith('#ifdef '):
                skip_stack.append(True)  # Skip #ifdef content, keep #else
                guard_stack.append('ifdef')
                i += 1
                continue

            # Handle #if
            elif stripped.startswith('#if '):
                skip_stack.append(True)
                guard_stack.append('if')
                i += 1
                continue

            # Handle #else
            elif stripped == '#else':
                if skip_stack:
                    # Invert the skip state
                    skip_stack[-1] = not skip_stack[-1]
                i += 1
                continue

            # Handle #elif
            elif stripped.startswith('#elif'):
                if skip_stack:
                    skip_stack[-1] = True
                i += 1
                continue

            # Handle #endif
            elif stripped.startswith('#endif'):
                if guard_stack:
                    guard_type = guard_stack.pop()
                    if guard_type != 'FNC' and skip_stack:
                        skip_stack.pop()
                i += 1
                continue

            # Handle #define - skip these lines
            elif stripped.startswith('#define '):
                i += 1
                continue

            # Regular line - include if not in a skipped block
            else:
                if not skip_stack or not any(skip_stack):
                    result.append(line)
                i += 1

        # Add const definitions at the top (after transforming types)
        const_lines = []
        for name, value in const_defines.items():
            # Determine type from value
            if value.startswith('vec4'):
                const_lines.append(f'const float4 {name} = {value};')
            elif value.startswith('vec3'):
                const_lines.append(f'const float3 {name} = {value};')
            elif value.startswith('vec2'):
                const_lines.append(f'const float2 {name} = {value};')
            else:
                const_lines.append(f'const float {name} = {value};')

        if const_lines:
            return '\n'.join(const_lines) + '\n\n' + '\n'.join(result)
        return '\n'.join(result)

    def _extract_const_definition(self, lines: List[str], start_idx: int, const_name: str) -> Optional[str]:
        """
        Extract the default value from a constant definition block.

        Handles patterns like:
        1. Simple: #ifndef X / #define X value / #endif
        2. Nested: #ifndef X / #ifdef Y / #define X val1 / #else / #define X val2 / #endif / #endif

        Returns the default value (from #else branch or simple definition), or None if not a const def.
        """
        # Look for #define CONST_NAME in the block
        depth = 1
        i = start_idx + 1
        last_define_value = None
        in_else = False

        while i < len(lines) and depth > 0:
            l = lines[i].strip()

            if l.startswith('#if'):
                depth += 1
            elif l.startswith('#endif'):
                depth -= 1
            elif l == '#else':
                in_else = True
            elif l.startswith('#define ' + const_name):
                # Extract the value
                match = re.match(r'#define\s+' + re.escape(const_name) + r'\s+(.+)', l)
                if match:
                    value = match.group(1).strip()
                    # Prefer #else branch value (default), otherwise first found
                    if in_else or last_define_value is None:
                        last_define_value = value
                    if in_else:
                        # Found the default value, use this
                        return value

            i += 1

        return last_define_value

    def _strip_include_guards(self, source: str) -> str:
        """Strip include guard patterns while keeping content."""
        # Pattern for FNC_ guards
        pattern = re.compile(
            r'#ifndef\s+(FNC_\w+)\s*\n'
            r'#define\s+\1\s*\n'
            r'(.*?)'
            r'\n#endif',
            re.DOTALL
        )

        while pattern.search(source):
            source = pattern.sub(r'\2', source)

        return source

    def _simplify_conditionals(self, source: str) -> str:
        """Simplify conditional preprocessor blocks."""
        # Remove #ifdef GL_ES blocks (assume not ES for SkSL)
        source = re.sub(
            r'#ifdef\s+GL_ES\s*\n.*?#endif',
            '',
            source,
            flags=re.DOTALL
        )

        # Remove #if defined(GL_ES) blocks
        source = re.sub(
            r'#if\s+defined\s*\(\s*GL_ES\s*\)\s*\n.*?#endif',
            '',
            source,
            flags=re.DOTALL
        )

        # Handle #if __VERSION__ >= 300 - keep the modern version
        source = re.sub(
            r'#if\s+__VERSION__\s*>=\s*300\s*\n(.*?)(?:#else\s*\n.*?)?#endif',
            r'\1',
            source,
            flags=re.DOTALL
        )

        # Handle #ifdef FEATURE / #else / #endif - keep the #else branch (default behavior)
        # This handles cases like #ifdef RANDOM_SINLESS where we want the default (non-sinless)
        source = re.sub(
            r'#ifdef\s+\w+\s*\n.*?#else\s*\n(.*?)#endif',
            r'\1',
            source,
            flags=re.DOTALL
        )

        # Handle #ifndef CONSTANT / #ifdef OPTION / #define / #else / #define / #endif / #endif
        # For nested conditionals with defines, extract the default define
        # This handles patterns like RANDOM_SCALE definition
        source = self._handle_nested_defines(source)

        # Remove remaining simple #ifdef/#endif pairs (no else branch - just remove the block)
        source = re.sub(
            r'#ifdef\s+\w+\s*\n.*?#endif',
            '',
            source,
            flags=re.DOTALL
        )

        # Remove remaining simple #ifndef/#endif pairs
        source = re.sub(r'#ifndef\s+\w+\s*\n', '', source)
        source = re.sub(r'#else\s*\n', '', source)
        source = re.sub(r'#endif\s*(?://.*)?(?:\n|$)', '\n', source)
        source = re.sub(r'#if\s+.*?\n', '', source)

        return source

    def _handle_nested_defines(self, source: str) -> str:
        """Handle nested #ifndef/#ifdef blocks that define constants."""
        # Pattern for: #ifndef CONST \n #ifdef OPTION \n #define CONST val1 \n #else \n #define CONST val2 \n #endif \n #endif
        # We want to extract the #else branch (default value)
        pattern = re.compile(
            r'#ifndef\s+(\w+)\s*\n'
            r'#ifdef\s+\w+\s*\n'
            r'#define\s+\1\s+[^\n]+\n'
            r'#else\s*\n'
            r'(#define\s+\1\s+[^\n]+)\n'
            r'#endif\s*\n'
            r'#endif',
            re.MULTILINE
        )

        def replace_with_const(match):
            const_name = match.group(1)
            define_line = match.group(2)
            # Extract the value from #define CONST value
            value_match = re.match(r'#define\s+\w+\s+(.+)', define_line)
            if value_match:
                value = value_match.group(1).strip()
                # Convert to SkSL const declaration
                return f'const float4 {const_name} = {value};'
            return ''

        source = pattern.sub(replace_with_const, source)
        return source

    def _transform_syntax(self, source: str) -> str:
        """Apply GLSL to SkSL syntax transformations."""
        # Apply type mappings
        for pattern, replacement in TYPE_MAPPINGS:
            source = re.sub(pattern, replacement, source)

        # Remove precision qualifiers
        for pattern, replacement in PRECISION_REMOVALS:
            source = re.sub(pattern, replacement, source)

        # Apply function mappings
        for pattern, replacement in FUNCTION_MAPPINGS:
            source = re.sub(pattern, replacement, source)

        # Apply built-in variable mappings
        for pattern, replacement in BUILTIN_MAPPINGS:
            source = re.sub(pattern, replacement, source)

        # Handle matrix constructor transposition (GLSL column-major to SkSL row-major)
        source = self._transpose_matrix_constructors(source)

        return source

    def _transpose_matrix_constructors(self, source: str) -> str:
        """
        Transpose matrix constructor arguments from GLSL column-major to SkSL row-major.

        GLSL mat2(a,b,c,d) = columns [(a,b), (c,d)]
        SkSL float2x2(a,b,c,d) = rows [(a,b), (c,d)]

        So mat2(a,b,c,d) should become float2x2(a,c,b,d) in SkSL.
        """
        # For now, this is a complex transformation that requires parsing.
        # We'll handle the most common patterns.

        # mat2(a, b, c, d) -> float2x2(a, c, b, d)
        # This is tricky because arguments could be expressions.
        # For simple cases with 4 numeric/variable arguments:

        def transpose_mat2(match):
            args = match.group(1)
            # Try to split by comma, accounting for nested parentheses
            parts = self._split_args(args)
            if len(parts) == 4:
                # Transpose: (0,1,2,3) -> (0,2,1,3)
                return f'float2x2({parts[0]}, {parts[2]}, {parts[1]}, {parts[3]})'
            # If not 4 args, might be constructing from vectors or scalar
            return f'float2x2({args})'

        def transpose_mat3(match):
            args = match.group(1)
            parts = self._split_args(args)
            if len(parts) == 9:
                # Transpose 3x3: column-major to row-major
                # (0,1,2,3,4,5,6,7,8) -> (0,3,6,1,4,7,2,5,8)
                return f'float3x3({parts[0]}, {parts[3]}, {parts[6]}, {parts[1]}, {parts[4]}, {parts[7]}, {parts[2]}, {parts[5]}, {parts[8]})'
            return f'float3x3({args})'

        def transpose_mat4(match):
            args = match.group(1)
            parts = self._split_args(args)
            if len(parts) == 16:
                # Transpose 4x4
                # Column-major indices: 0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15
                # Row-major should be: 0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15
                indices = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
                transposed = [parts[i] for i in indices]
                return f'float4x4({", ".join(transposed)})'
            return f'float4x4({args})'

        # Apply transpositions - match float2x2 since we already converted mat2
        source = re.sub(r'float2x2\s*\(([^)]+)\)', transpose_mat2, source)
        source = re.sub(r'float3x3\s*\(([^)]+)\)', transpose_mat3, source)
        source = re.sub(r'float4x4\s*\(([^)]+)\)', transpose_mat4, source)

        return source

    def _split_args(self, args_str: str) -> List[str]:
        """Split function arguments, respecting nested parentheses."""
        args = []
        current = []
        depth = 0

        for char in args_str:
            if char == '(':
                depth += 1
                current.append(char)
            elif char == ')':
                depth -= 1
                current.append(char)
            elif char == ',' and depth == 0:
                args.append(''.join(current).strip())
                current = []
            else:
                current.append(char)

        if current:
            args.append(''.join(current).strip())

        return args

    def _cleanup(self, source: str) -> str:
        """Clean up the converted source."""
        # Remove multiple consecutive blank lines
        source = re.sub(r'\n{3,}', '\n\n', source)

        # Remove trailing whitespace from lines
        source = '\n'.join(line.rstrip() for line in source.split('\n'))

        # Ensure file ends with single newline
        source = source.strip() + '\n'

        return source


def convert_single_file(glsl_path: Path, lygia_root: Path, dry_run: bool = False) -> Tuple[bool, str]:
    """Convert a single GLSL file to SkSL."""
    converter = GLSLToSkSLConverter(lygia_root)

    try:
        sksl_content = converter.convert_file(glsl_path)
        sksl_path = glsl_path.with_suffix('.sksl')

        if dry_run:
            return True, f"Would create: {sksl_path}"

        sksl_path.write_text(sksl_content)
        return True, f"Created: {sksl_path}"
    except Exception as e:
        return False, f"Error converting {glsl_path}: {e}"


def convert_all(lygia_root: Path, dry_run: bool = False) -> Tuple[int, int]:
    """Convert all GLSL files in the LYGIA repository."""
    success_count = 0
    error_count = 0

    # Find all GLSL files
    glsl_files = list(lygia_root.rglob('*.glsl'))

    print(f"Found {len(glsl_files)} GLSL files to convert")

    for glsl_path in glsl_files:
        # Skip test files or example files if needed
        if 'test' in str(glsl_path).lower():
            continue

        success, message = convert_single_file(glsl_path, lygia_root, dry_run)

        if success:
            success_count += 1
            if not dry_run:
                print(f"  [OK] {glsl_path.relative_to(lygia_root)}")
        else:
            error_count += 1
            print(f"  [ERROR] {message}")

    return success_count, error_count


def check_up_to_date(lygia_root: Path) -> bool:
    """Check if all .sksl files are up to date with their .glsl counterparts."""
    glsl_files = list(lygia_root.rglob('*.glsl'))
    outdated = []
    missing = []

    for glsl_path in glsl_files:
        sksl_path = glsl_path.with_suffix('.sksl')

        if not sksl_path.exists():
            missing.append(glsl_path)
        elif sksl_path.stat().st_mtime < glsl_path.stat().st_mtime:
            outdated.append(glsl_path)

    if missing:
        print(f"Missing .sksl files for {len(missing)} .glsl files:")
        for path in missing[:10]:
            print(f"  {path.relative_to(lygia_root)}")
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more")

    if outdated:
        print(f"Outdated .sksl files for {len(outdated)} .glsl files:")
        for path in outdated[:10]:
            print(f"  {path.relative_to(lygia_root)}")
        if len(outdated) > 10:
            print(f"  ... and {len(outdated) - 10} more")

    return not (missing or outdated)


def main():
    parser = argparse.ArgumentParser(description='Convert GLSL shaders to SkSL format')
    parser.add_argument('files', nargs='*', help='Specific GLSL files to convert')
    parser.add_argument('--all', action='store_true', help='Convert all GLSL files')
    parser.add_argument('--check', action='store_true', help='Check if .sksl files are up to date')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be converted')
    parser.add_argument('--root', type=Path, default=Path(__file__).parent,
                        help='LYGIA root directory')

    args = parser.parse_args()

    lygia_root = args.root.resolve()

    if args.check:
        if check_up_to_date(lygia_root):
            print("All .sksl files are up to date")
            sys.exit(0)
        else:
            print("Some .sksl files need to be regenerated")
            sys.exit(1)

    if args.files:
        for file_path in args.files:
            glsl_path = Path(file_path).resolve()
            success, message = convert_single_file(glsl_path, lygia_root, args.dry_run)
            print(message)
    elif args.all or not args.files:
        success, errors = convert_all(lygia_root, args.dry_run)
        print(f"\nConversion complete: {success} succeeded, {errors} failed")
        sys.exit(0 if errors == 0 else 1)


if __name__ == '__main__':
    main()
