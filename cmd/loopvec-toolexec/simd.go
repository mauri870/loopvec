package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"
)

var (
	toolOnce    sync.Once
	simdEnabled bool
	toolVersion string
)

// probeTool runs the compiler's -V=full once. Its version string advertises
// the experiments it was built with.
func probeTool(tool string) {
	toolOnce.Do(func() {
		out, err := exec.Command(tool, "-V=full").Output()
		if err != nil {
			return
		}
		toolVersion = string(out)
		simdEnabled = strings.Contains(toolVersion, "simd")
	})
}

// simdOn reports whether the compiler that tool points to was built with
// GOEXPERIMENT=simd.
func simdOn(tool string) bool {
	probeTool(tool)
	return simdEnabled
}

// releaseRE matches a Go version as a whole word: a release and its patch
// (go1.27.3), a prerelease (go1.28rc1), a development build (go1.28-6ae0b1f8a9)
// or a vendor's build (go1.27.3-acme).
var releaseRE = regexp.MustCompile(`go1\.[^\s]+`)

// release returns the Go version in s, a compiler's -V=full output or a
// runtime.Version, without the experiments: the compiler separates them with a
// space (go1.27.3 X:simd), but a program built with an experiment reports its
// version with a dash when the version has none (go1.27.3-X:simd).
func release(s string) string {
	v, _, _ := strings.Cut(releaseRE.FindString(s), "-X:")
	return v
}

// toolchainRelease returns the Go version (such as go1.27.3) of the compiler
// probed by simdOn.
func toolchainRelease() string { return release(toolVersion) }

// builtRelease returns the Go version this program was built with. It must be
// the toolchain's exact version, patch included: the simd package can change
// in a patch release without go/types seeing it (go1.27.0 declares
// ShiftAllRight(uint64) but compiles it as taking a uint8; go1.27.1 takes a
// uint64), and then the rewritten package type-checks here but does not
// compile.
func builtRelease() string { return release(runtime.Version()) }

// build holds the per-build state shared by the wrapper processes of one go
// command invocation. It lives in the go command's work directory, so it is
// discarded together with the build.
type build struct {
	tool string
	work string
	dir  string
}

// newBuild derives the work directory from the importcfg path the go command
// passes to compile and link ($WORK/bNNN/importcfg).
func newBuild(tool, importcfgPath string) (*build, error) {
	work := filepath.Dir(filepath.Dir(importcfgPath))
	dir := filepath.Join(work, "loopvec-toolexec")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	return &build{tool: tool, work: work, dir: dir}, nil
}

// goCommand runs the go command belonging to the toolchain that tool is part
// of, marked so the wrapper does not rewrite its compiles again.
func (b *build) goCommand(args ...string) ([]byte, error) {
	return b.goCommandIn(b.dir, args...)
}

// goCommandIn is goCommand run in dir.
func (b *build) goCommandIn(dir string, args ...string) ([]byte, error) {
	return b.goCommandEnv(dir, nil, args...)
}

// goCommandEnv is goCommandIn with extra environment variables, which override
// the inherited ones.
func (b *build) goCommandEnv(dir string, env []string, args ...string) ([]byte, error) {
	goroot := filepath.Dir(filepath.Dir(filepath.Dir(filepath.Dir(b.tool)))) // GOROOT/pkg/tool/GOOS_GOARCH/compile
	cmd := exec.Command(filepath.Join(goroot, "bin", "go"), args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), nestedEnv+"=1", "GOTOOLCHAIN=local")
	cmd.Env = append(cmd.Env, env...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("go %s: %w\n%s", strings.Join(args, " "), err, stderr.String())
	}
	return out, nil
}

// skipSet returns the packages that must not be rewritten: everything simd and
// the runtime depend on. Rewritten code imports simd, so rewriting any of them
// would create an import cycle.
func (b *build) skipSet() (map[string]bool, error) {
	out, err := b.cached("skip", b.listSkip)
	if err != nil {
		return nil, err
	}
	return importPaths(out), nil
}

// listSkip lists, one import path a line, everything simd and the runtime
// depend on.
func (b *build) listSkip() ([]byte, error) {
	return b.goCommand("list", "-deps", "-f", "{{.ImportPath}}", "simd", "runtime")
}

// importPaths returns the set of import paths in a go list listing.
func importPaths(listing []byte) map[string]bool {
	set := map[string]bool{}
	for path := range strings.FieldsSeq(string(listing)) {
		set[path] = true
	}
	return set
}

// exports returns the export data archives of simd and everything it depends
// on. They are built through this wrapper so they are the very objects the
// enclosing build uses for the shared packages.
func (b *build) exports() (map[string]string, error) {
	self, err := os.Executable()
	if err != nil {
		return nil, err
	}
	out, err := b.cached("exports", func() ([]byte, error) {
		list := func(env ...string) ([]byte, error) {
			return b.goCommandEnv(b.dir, env, "list", "-deps", "-export", "-toolexec="+self,
				"-f", "{{.ImportPath}}={{.Export}}", "simd")
		}
		out, err := list()
		if err != nil || exportsAreArchives(out) {
			return out, err
		}
		// A toolchain whose go list -export writes the export data tools read
		// returns files the compiler cannot import. Its go command still has a
		// switch, meant for its own tests, that returns the compiler's archives;
		// turning the GOEXPERIMENT off instead would change the object header and
		// the compiler would reject the archives. If the switch goes away this
		// fails and the package is left alone, as on any other lookup error.
		return list("TESTGO_EXPORT_ARCHIVE=1")
	})
	if err != nil {
		return nil, err
	}
	exports := map[string]string{}
	for line := range strings.SplitSeq(string(out), "\n") {
		path, file, ok := strings.Cut(strings.TrimSpace(line), "=")
		if ok && file != "" {
			exports[path] = file
		}
	}
	return exports, nil
}

// exportsAreArchives reports whether the first file listed by exports is an
// archive, which is what the compiler reads.
func exportsAreArchives(listing []byte) bool {
	for line := range strings.SplitSeq(string(listing), "\n") {
		_, file, ok := strings.Cut(strings.TrimSpace(line), "=")
		if !ok || file == "" {
			continue
		}
		f, err := os.Open(file)
		if err != nil {
			return false
		}
		defer func() { _ = f.Close() }()
		head := make([]byte, 8)
		n, _ := io.ReadFull(f, head)
		return string(head[:n]) == "!<arch>\n"
	}
	return true
}

// cached computes name once per build. Concurrent wrapper processes wait on a
// lock instead of repeating the work, and a failure is remembered as well.
func (b *build) cached(name string, compute func() ([]byte, error)) ([]byte, error) {
	unlock, err := lockFile(filepath.Join(b.dir, name+".lock"))
	if err != nil {
		return nil, err
	}
	defer unlock()
	path := filepath.Join(b.dir, name)
	if data, err := os.ReadFile(path + ".err"); err == nil {
		return nil, fmt.Errorf("%s", data)
	}
	if data, err := os.ReadFile(path); err == nil {
		return data, nil
	}
	data, err := compute()
	if err != nil {
		_ = os.WriteFile(path+".err", []byte(err.Error()), 0o644)
		return nil, err
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return nil, err
	}
	return data, nil
}
