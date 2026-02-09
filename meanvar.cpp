#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <ios>
#include <iostream>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define FILEN "measurement_data_float64.bin"
#define FILEH "measurement_data_2024_uint8.bin"

void mmapfile(const char *filepath, int &fd, struct stat &sb, double *&data) {
  fd = open(filepath, O_RDONLY);
  if (fstat(fd, &sb) == -1)
    std::cerr << "Error opening file" << std::endl;
  data = (double *)mmap(NULL, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
  if (data == MAP_FAILED)
    std::cerr << "mmap failed" << std::endl;
}
void mmapfile8(const char *filepath, int &fd, struct stat &sb, uint8_t *&data) {
  fd = open(filepath, O_RDONLY);
  if (fstat(fd, &sb) == -1)
    std::cerr << "Error opening file" << std::endl;
  data = (uint8_t *)mmap(NULL, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
  if (data == MAP_FAILED)
    std::cerr << "mmap failed" << std::endl;
}
void report(const char *method, const long double &mean, const long double &var,
            std::chrono::high_resolution_clock::time_point start,
            std::chrono::high_resolution_clock::time_point end) {
  std::cout << "====================" << std::endl;
  std::cout << "[" << method << "]" << std::endl;
  std::cout << "\tMEAN: " << mean << std::endl;
  std::cout << "\tVARIANCE: " << var << std::endl;
  std::cout << "Elapsed time: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(end -
                                                                     start)
                   .count()
            << "ms" << std::endl;
  std::cout << "====================" << std::endl;
}
void naive(double *&data, int &nsamples, long double &mean, long double &var) {
  long double sum = 0, sum2 = 0;
  for (size_t i = 0; i < nsamples; ++i) {
    sum += data[i];
    sum2 += (data[i] * data[i]);
  }
  var = (sum2 - (sum * sum) / nsamples) / nsamples;
  mean = sum / nsamples;
}

void welford(double *&data, int &nsamples, int &count, long double &mean,
             long double &var) {
  long double mean_prev = 0, M2 = 0;
  for (size_t i = 0; i < nsamples; ++i) {
    count += 1;
    mean_prev = mean;
    mean += (data[i] - mean) / count;
    M2 += (data[i] - mean_prev) * (data[i] - mean);
  }
  var = M2 / count;
}

void onepass(double *&data, int &nsamples, int &count, long double &mean,
             long double &var) {
  long double cs2 = 0;
  for (size_t i = 0; i < nsamples; ++i) {
    count += 1; // for Q u {x}
    cs2 += (data[i] - mean) * (data[i] - mean) * (count - 1) / count; // CS2(Q')
    mean += (data[i] - mean) / count;                                 // M1(Q')
  }
  var = cs2 / count;
}
void histogram(uint8_t *&data, int &nsamples, int &count, double &mean,
               double &var) {
  int hist[256] = {0};
  double sum = 0, sum2 = 0;
  for (size_t i = 0; i < nsamples; ++i) {
    hist[data[i]] += 1;
  }
  for (int i = 0; i < 256; i++) {
    if (hist[i] == 0)
      continue;
    count += hist[i];
    sum += static_cast<double>(i) * hist[i];
    sum2 += static_cast<double>(i) * i * hist[i];
  }
  mean = sum / count;
  var = (sum2 / count) - mean * mean;
}
int main(int argc, char *argv[]) {
  double x; // sample holder
  int N;    // counter
  std::cout << std::fixed
            << std::setprecision(
                   std::numeric_limits<const long double>::max_digits10);
  double *data;
  uint8_t *data8;
  struct stat sb;
  int fd, num_samples;
  madvise(data, sb.st_size, MADV_SEQUENTIAL);
  if (argc == 1) {
    std::cout << "MUST USE ARGUMENT: " << std::endl;
    std::cout << "\t-naive\n\t-welford\n\t-onepass\n\t-histogram" << std::endl;
  } else if (std::strcmp(argv[1], "naive") == 0) {
    /*=========================
     * [NAIVE APPROACH]
     * =======================*/
    mmapfile(FILEN, fd, sb, data);
    num_samples = sb.st_size / sizeof(double);
    long double mean_naive = 0, var_naive = 0;
    auto start = std::chrono::high_resolution_clock::now(); // time start
    naive(data, num_samples, mean_naive, var_naive);
    auto end = std::chrono::high_resolution_clock::now();
    report("NAIVE", mean_naive, var_naive, start, end);
  } else if (std::strcmp(argv[1], "welford") == 0) {
    /*=========================
     * [WELFORD APPROACH]
     * =======================*/
    mmapfile(FILEN, fd, sb, data);
    num_samples = sb.st_size / sizeof(double);
    N = 0;
    long double mean_welford = 0, var_welford = 0;
    auto start = std::chrono::high_resolution_clock::now(); // time start
    welford(data, num_samples, N, mean_welford, var_welford);
    auto end = std::chrono::high_resolution_clock::now();
    report("WELFORD", mean_welford, var_welford, start, end);
  } else if (std::strcmp(argv[1], "onepass") == 0) {
    /*=========================
     * [ONE-PASS ARBITRARY APPROACH]
     * =======================*/
    mmapfile(FILEN, fd, sb, data);
    num_samples = sb.st_size / sizeof(double);
    N = 0;
    long double mean_one = 0, var_one = 0;
    auto start = std::chrono::high_resolution_clock::now(); // time start
    onepass(data, num_samples, N, mean_one, var_one);
    auto end = std::chrono::high_resolution_clock::now(); // time start
    report("ONE-PASS", mean_one, var_one, start, end);
  } else if (std::strcmp(argv[1], "histogram") == 0) {
    /*=========================
     * [HISTOGRAM APPROACH]
     * =======================*/
    mmapfile8(FILEH, fd, sb, data8);
    num_samples = sb.st_size / sizeof(double);
    double mean_hist = 0, var_hist = 0;
    auto start = std::chrono::high_resolution_clock::now(); // time start
    histogram(data8, num_samples, N, mean_hist, var_hist);
    auto end = std::chrono::high_resolution_clock::now(); // time start
    report("HISTOGRAM", mean_hist, var_hist, start, end);
  }
  munmap(data, sb.st_size);
  close(fd);
  return 0;
}
