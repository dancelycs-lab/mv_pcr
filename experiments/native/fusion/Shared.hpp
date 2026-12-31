#pragma once

#include <fstream>

class SharedStream;

extern float globalCurrentLength;
extern unique_ptr<SharedStream> logger;
extern bool writeResult;

// This class is used to write data to a file.
class SharedStream {
public:
  SharedStream(const std::string& filename, const std::string& separator = ",") :
    Separator(separator) {

    Ofs.open(filename);
    if (!Ofs.is_open()) {
      throw std::runtime_error("Failed to open file: " + filename);
    }
  }

  ~SharedStream() {
    if (Ofs.is_open()) {
      Ofs.close();
    }
  }

  static string GenerateTimestampedFilename(const string& baseName) {
    std::time_t now = std::time(nullptr);
    std::tm localTime;
    if (localtime_r(&now, &localTime) == nullptr) {
      throw std::runtime_error("Failed to get local time");
    }

    // Format timestamp
    std::ostringstream oss;
    oss << baseName << "_"
      << std::put_time(&localTime, "%Y-%m-%d_%H-%M-%S")
      << ".csv";

    return oss.str();
  }

  template <typename T, typename... Args>
  void Write(T&& first, Args&&... args) {
    Ofs << std::forward<T>(first);

    if constexpr (sizeof...(args) > 0) {
      Ofs << Separator;
    }
    Write(std::forward<Args>(args)...);
  }

  template <typename T, typename... Args>
  void WriteThenSep(T&& first, Args&&... args) {
    Ofs << std::forward<T>(first);
    Ofs << Separator;
    WriteThenSep(std::forward<Args>(args)...);
  }


  template <typename T, typename... Args>
  void WriteLine(T&& first, Args&&... args) {
    Ofs << std::forward<T>(first);
    if constexpr (sizeof...(args) > 0) {
      Ofs << Separator;
    }

    WriteLine(std::forward<Args>(args)...);
  }

  void EndLine() {
    Ofs << std::endl;
  }

private:
  std::ofstream Ofs;
  std::string Separator;

  void Write() {}
  void WriteThenSep() {}
  void WriteLine() {
    Ofs << std::endl;
  }

};

