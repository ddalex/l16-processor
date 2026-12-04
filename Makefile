# L16 Processor - Development Makefile
# Usage: make <target>

.PHONY: help install dev-install lint format typecheck test test-fast test-cov check clean build docs

# Default target
help:
	@echo "L16 Processor Development Commands"
	@echo "==================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install      Install package in production mode"
	@echo "  make dev-install  Install package with dev dependencies + pre-commit"
	@echo ""
	@echo "Quality:"
	@echo "  make lint         Run ruff linter"
	@echo "  make format       Format code with ruff"
	@echo "  make typecheck    Run pyright + mypy type checkers"
	@echo "  make test         Run all tests with coverage"
	@echo "  make test-fast    Run tests without coverage (faster)"
	@echo "  make check        Run all checks (lint + typecheck + test)"
	@echo ""
	@echo "Build:"
	@echo "  make build        Build distribution packages"
	@echo "  make clean        Remove build artifacts and caches"
	@echo ""
	@echo "Other:"
	@echo "  make docs         Generate API documentation"
	@echo "  make benchmark    Run performance benchmarks"

# =============================================================================
# Setup
# =============================================================================

install:
	pip install -e .

dev-install:
	pip install -e ".[dev]"
	pre-commit install
	pre-commit install --hook-type commit-msg
	@echo ""
	@echo "Development environment ready!"
	@echo "Pre-commit hooks installed."

# =============================================================================
# Quality Checks
# =============================================================================

lint:
	@echo "Running ruff linter..."
	ruff check src/ tests/

format:
	@echo "Formatting code with ruff..."
	ruff format src/ tests/
	ruff check --fix src/ tests/

typecheck:
	@echo "Running pyright..."
	pyright src/
	@echo ""
	@echo "Running mypy..."
	mypy src/l16processor/

test:
	@echo "Running tests with coverage..."
	pytest --cov=l16processor --cov-report=term-missing --cov-report=html --cov-fail-under=95

test-fast:
	@echo "Running tests (no coverage)..."
	pytest -x -q

test-cov:
	@echo "Running tests and opening coverage report..."
	pytest --cov=l16processor --cov-report=html --cov-fail-under=95
	@echo "Opening coverage report..."
	xdg-open htmlcov/index.html 2>/dev/null || open htmlcov/index.html 2>/dev/null || echo "Open htmlcov/index.html in your browser"

# Full check - run before committing
check: lint typecheck test
	@echo ""
	@echo "All checks passed!"

# =============================================================================
# Build
# =============================================================================

build: clean
	@echo "Building distribution packages..."
	python -m build
	@echo ""
	@echo "Checking packages..."
	twine check dist/*

clean:
	@echo "Cleaning build artifacts..."
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf src/*.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Clean!"

# =============================================================================
# Documentation
# =============================================================================

docs:
	@echo "Generating API documentation..."
	@echo "TODO: Add pdoc or sphinx configuration"

# =============================================================================
# Benchmarks
# =============================================================================

benchmark:
	@echo "Running benchmarks..."
	python scripts/benchmark.py

# =============================================================================
# Development Shortcuts
# =============================================================================

# Quick iteration: format, lint, test fast
quick: format lint test-fast

# Pre-push check: everything
pre-push: check
	@echo ""
	@echo "Ready to push!"
