#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <rclcpp/serialized_message.hpp>

namespace mpc_offline {

struct TopicInfo { uint16_t id; std::string name; std::string type; };
struct Record { uint64_t offset_ns; uint16_t topic_id; std::vector<uint8_t> payload; };
struct Archive { uint64_t first_timestamp_ns; std::vector<TopicInfo> topics; std::vector<Record> records; };

template <typename T>
T read(std::ifstream& stream) {
    T value{};
    stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!stream) throw std::runtime_error("truncated offline archive");
    return value;
}

inline std::string read_string(std::ifstream& stream, uint16_t length) {
    std::string value(length, '\0');
    stream.read(value.data(), length);
    if (!stream) throw std::runtime_error("truncated offline archive string");
    return value;
}

inline Archive load(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open offline archive: " + path);
    char magic[8]{};
    stream.read(magic, sizeof(magic));
    if (std::string(magic, sizeof(magic)) != "MPCINP01")
        throw std::runtime_error("invalid archive magic");
    if (read<uint32_t>(stream) != 1) throw std::runtime_error("unsupported archive version");
    Archive archive;
    archive.first_timestamp_ns = read<uint64_t>(stream);
    const uint32_t topic_count = read<uint32_t>(stream);
    for (uint32_t i = 0; i < topic_count; ++i) {
        TopicInfo topic;
        topic.id = read<uint16_t>(stream);
        topic.name = read_string(stream, read<uint16_t>(stream));
        topic.type = read_string(stream, read<uint16_t>(stream));
        archive.topics.push_back(std::move(topic));
    }
    while (stream.peek() != std::ifstream::traits_type::eof()) {
        Record record;
        record.offset_ns = read<uint64_t>(stream);
        record.topic_id = read<uint16_t>(stream);
        const uint32_t size = read<uint32_t>(stream);
        record.payload.resize(size);
        stream.read(reinterpret_cast<char*>(record.payload.data()), size);
        if (!stream) throw std::runtime_error("truncated offline archive payload");
        archive.records.push_back(std::move(record));
    }
    return archive;
}

class Writer {
public:
    Writer(const std::string& path, std::vector<TopicInfo> topics)
        : stream_(path, std::ios::binary), topics_(std::move(topics)) {
        if (!stream_) throw std::runtime_error("cannot create output archive: " + path);
        stream_.write("MPCOUT01", 8);
        write_value<uint32_t>(1);
        write_value<uint64_t>(0);
        write_value<uint32_t>(static_cast<uint32_t>(topics_.size()));
        for (const auto& topic : topics_) {
            write_value<uint16_t>(topic.id);
            write_string(topic.name);
            write_string(topic.type);
        }
    }

    void write(uint64_t offset_ns, uint16_t topic_id, const rclcpp::SerializedMessage& message) {
        const auto& data = message.get_rcl_serialized_message();
        write_value(offset_ns);
        write_value(topic_id);
        write_value(static_cast<uint32_t>(data.buffer_length));
        stream_.write(reinterpret_cast<const char*>(data.buffer), data.buffer_length);
    }

private:
    template <typename T> void write_value(T value) {
        stream_.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }
    void write_string(const std::string& value) {
        write_value(static_cast<uint16_t>(value.size()));
        stream_.write(value.data(), value.size());
    }
    std::ofstream stream_;
    std::vector<TopicInfo> topics_;
};

}  // namespace mpc_offline
